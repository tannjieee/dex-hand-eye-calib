"""Unit and end-to-end tests for Multi-View (6M+N)-DoF Bundle Adjustment, Active NBV, and Coarse Init."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from dex_hand_eye_calib.core.active_nbv import (
    ClosedLoopConfig,
    FastFisherBank,
    _weighted_inv_trace_cholesky,
    build_safe_candidate_pool,
    order_poses_min_travel,
    render_convergence_plot,
    run_simulated_closed_loop,
)
from dex_hand_eye_calib.core.coarse_init import (
    coarse_global_init_from_motion,
    coarse_global_init_static_palm,
)
from dex_hand_eye_calib.core.multiview import (
    MultiViewCalibrationSolver,
    _solve_block_arrow_schur,
)
from dex_hand_eye_calib.core.pinhole import look_at_T_cb, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.types import (
    CameraIntrinsics,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.models.hand_spec import load_hand_spec
from dex_hand_eye_calib.models.pose_planner import load_pose_library
from dex_hand_eye_calib.models.safety import HandSafetyChecker


def test_block_arrow_schur_matches_dense_solve_and_cholesky_trace() -> None:
    rng = np.random.default_rng(2026)
    M, dof = 3, 21
    dim = 6 * M + dof
    # Construct random block-arrow SPD system (zero off-diagonal between distinct camera blocks)
    JTJ = np.zeros((dim, dim), dtype=np.float64)
    for c in range(M):
        A = rng.normal(size=(40, 6))
        Aq = rng.normal(size=(40, dof)) * 0.3
        c0, c1 = 6 * c, 6 * c + 6
        JTJ[c0:c1, c0:c1] += A.T @ A
        JTJ[c0:c1, 6 * M :] += A.T @ Aq
        JTJ[6 * M :, c0:c1] += Aq.T @ A
        JTJ[6 * M :, 6 * M :] += Aq.T @ Aq

    Lambda_prior = np.diag(rng.uniform(0.5, 5.0, size=dim))
    lam_diag = rng.uniform(1.0, 20.0, size=dim)
    rhs = rng.normal(size=dim)

    dx_schur = _solve_block_arrow_schur(JTJ, Lambda_prior, lam_diag, rhs, M, dof)
    dx_dense = np.linalg.solve(JTJ + Lambda_prior + np.diag(lam_diag), rhs)
    assert np.allclose(dx_schur, dx_dense, rtol=1e-11, atol=1e-12)

    H_spd = JTJ + Lambda_prior + np.diag(lam_diag)
    w = rng.uniform(0.1, 10.0, size=dim)
    tr_chol = _weighted_inv_trace_cholesky(H_spd, np.sqrt(w))
    tr_inv = float(np.sum(w * np.diag(np.linalg.inv(H_spd))))
    assert np.isclose(tr_chol, tr_inv, rtol=1e-10)


def test_multiview_dual_camera_bundle_adjustment_revo3_right() -> None:
    spec = load_hand_spec("revo3_right")
    poses_all = load_pose_library("revo3_right_zeros_24", spec)
    poses = [poses_all[i] for i in (0, 2, 3, 5, 7, 11, 13, 16, 20, 22)]

    intr0 = CameraIntrinsics(width=480, height=360, fx=440.0, fy=440.0, cx=239.5, cy=179.5)
    intr1 = CameraIntrinsics(width=400, height=300, fx=340.0, fy=340.0, cx=199.5, cy=149.5)

    T_cb0_gt = look_at_T_cb(np.array([0.33, -0.05, 0.23]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
    T_cb1_gt = look_at_T_cb(np.array([0.23, 0.07, 0.14]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
    T_bc0_gt, T_bc1_gt = T_cb0_gt.inverse(), T_cb1_gt.inverse()

    rng = np.random.default_rng(99)
    dq_gt_deg = rng.uniform(-2.2, 2.2, size=spec.dof)
    dq_gt_rad = np.deg2rad(dq_gt_deg)

    rig0 = SimulatedCalibrationRig(spec, intr0, T_bc0_gt, dq_gt_rad, image_noise_std=0.8, depth_noise_m=0.0, seed=11)
    rig1 = SimulatedCalibrationRig(spec, intr1, T_bc1_gt, dq_gt_rad, image_noise_std=0.8, depth_noise_m=0.0008, seed=22)
    obs0 = rig0.generate_dataset(poses, include_depth=False)
    obs1 = rig1.generate_dataset(poses, include_depth=True)

    R0p, t0p = perturb_T_cb_around_pivot(
        T_cb0_gt.R, T_cb0_gt.t, np.array([0.004, -0.003, 0.004, 0.02, -0.015, 0.015]), spec.palm_pivot_base_m
    )
    R1p, t1p = perturb_T_cb_around_pivot(
        T_cb1_gt.R, T_cb1_gt.t, np.array([-0.003, 0.004, -0.004, -0.018, 0.02, -0.015]), spec.palm_pivot_base_m
    )

    with MultiViewCalibrationSolver(spec, [intr0, intr1], camera_ids=["hik_mono", "d405_rgbd"]) as mv:
        cfg = SolverConfig.for_intrinsics(390.0, fast_online=False, use_depth=True, depth_weight=0.25, verbose=False)
        res = mv.solve(
            [obs0, obs1],
            T_base_camera_inits=[SE3Transform(R0p, t0p).inverse(), SE3Transform(R1p, t1p).inverse()],
            dq_0_init_rad=np.zeros(spec.dof),
            config=cfg,
        )

    p0, r0 = res.per_camera_results[0].T_base_camera.delta_to(T_bc0_gt)
    p1, r1 = res.per_camera_results[1].T_base_camera.delta_to(T_bc1_gt)
    assert p0 < 1.5 and r0 < 0.45, f"cam0 err too high: {p0:.3f}mm / {r0:.3f}deg"
    assert p1 < 1.5 and r1 < 0.45, f"cam1 err too high: {p1:.3f}mm / {r1:.3f}deg"
    assert float(np.median(np.abs(res.dq_0_deg - dq_gt_deg))) < 0.35

    # Verify pairwise relative baseline accuracy
    gt_baseline_mm = float(np.linalg.norm(T_bc0_gt.inverse().compose(T_bc1_gt).t) * 1000.0)
    est_baseline_mm = res.pairwise_transforms["hik_mono_to_d405_rgbd"]["baseline_mm"]
    assert abs(est_baseline_mm - gt_baseline_mm) < 2.0


def test_closed_loop_active_nbv_on_custom_6dof_toy_hand(tmp_path: Path) -> None:
    spec = load_hand_spec("toy_3finger_6dof")
    assert spec.dof == 6
    checker = HandSafetyChecker(spec, collision_margin_m=0.004)
    pool = build_safe_candidate_pool(spec, checker, min_clearance_mm=2.0, limit_margin_deg=2.5)
    assert len(pool) >= 16

    ordered = order_poses_min_travel([(n, q) for n, q, _ in pool[:6]], spec.open_pose_rad, checker, min_clearance_mm=2.0)
    assert len(ordered) == 6

    intr = CameraIntrinsics(width=320, height=240, fx=280.0, fy=280.0, cx=159.5, cy=119.5)
    T_cb_gt = look_at_T_cb(np.array([0.24, -0.03, 0.14]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
    T_bc_gt = T_cb_gt.inverse()
    dq_gt_deg = np.array([2.2, -1.8, -2.0, 2.4, 1.5, -2.1], dtype=np.float64)
    dq_gt_rad = np.deg2rad(dq_gt_deg)

    rig = SimulatedCalibrationRig(spec, intr, T_bc_gt, dq_gt_rad, image_noise_std=0.6, depth_noise_m=0.0006, seed=7)
    Rp, tp = perturb_T_cb_around_pivot(
        T_cb_gt.R, T_cb_gt.t, np.array([0.003, -0.003, 0.004, 0.02, -0.015, 0.015]), spec.palm_pivot_base_m
    )

    cl_cfg = ClosedLoopConfig(
        optimize_joints=True,
        max_rounds=2,
        min_rounds=1,
        batch_size=4,
        min_pose_sep_deg=8.0,
        verbose=False,
    )
    mv_res, history, _ = run_simulated_closed_loop(
        spec,
        [rig],
        T_bc_inits=[SE3Transform(Rp, tp).inverse()],
        num_seed=6,
        num_val=2,
        cl_config=cl_cfg,
    )
    assert len(history) >= 2
    plot_p = render_convergence_plot(history, tmp_path / "conv.png")
    assert plot_p.is_file() and plot_p.stat().st_size > 5000

    pos_err, rot_err = mv_res.per_camera_results[0].T_base_camera.delta_to(T_bc_gt)
    assert pos_err < 1.5 and rot_err < 0.5
    assert float(np.mean(np.abs(mv_res.dq_0_deg - dq_gt_deg))) < 0.55


def test_rgbd_clutter_masked_and_static_coarse_init() -> None:
    spec = load_hand_spec("toy_3finger_6dof")
    intr = CameraIntrinsics(width=320, height=240, fx=280.0, fy=280.0, cx=159.5, cy=119.5)
    T_cb_gt = look_at_T_cb(np.array([0.24, 0.0, 0.08]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
    T_bc_gt = T_cb_gt.inverse()

    checker = HandSafetyChecker(spec, collision_margin_m=0.004)
    from dex_hand_eye_calib.core.active_nbv import build_default_seed_and_val_poses
    from dex_hand_eye_calib.models.pose_planner import CalibrationPose

    seed_p, _ = build_default_seed_and_val_poses(spec, checker, num_seed=5, num_val=2)
    poses = [CalibrationPose(name=n, split="train", q_cad_rad=q) for n, q in seed_p]
    rig = SimulatedCalibrationRig(spec, intr, T_bc_gt, np.zeros(spec.dof), image_noise_std=0.5, depth_noise_m=0.0005, seed=3)
    obs = rig.generate_dataset(poses, include_depth=True)

    # Inject bright moving background clutter at z = 1.2 m in top-left corner across frames
    grays_cluttered = []
    depths = []
    for k, o in enumerate(obs):
        g = o.frame.gray.copy()
        d = o.frame.depth_m.copy()
        x0 = 10 + 18 * k
        g[10:70, x0 : x0 + 45] = 240
        d[10:70, x0 : x0 + 45] = 1.25
        grays_cluttered.append(g)
        depths.append(d)

    T_est_motion = coarse_global_init_from_motion(
        spec,
        grays_cluttered,
        [o.q_meas_raw_rad for o in obs],
        intr,
        depths_m=depths,
        max_fg_depth_m=0.48,
        verbose=False,
    )
    pos_e, rot_e = T_est_motion.delta_to(T_bc_gt)
    assert pos_e < 45.0 and rot_e < 25.0

    T_est_static = coarse_global_init_static_palm(
        spec,
        obs[0].frame.gray,
        obs[0].q_meas_raw_rad,
        intr,
        depth_m=obs[0].frame.depth_m,
        verbose=False,
    )
    pos_s, rot_s = T_est_static.delta_to(T_bc_gt)
    assert pos_s < 50.0 and rot_s < 30.0
