"""End-to-end synthetic closed-loop convergence tests for all 3 calibration modes + RGB-D depth."""
from __future__ import annotations

import numpy as np

from dex_hand_eye_calib.core.pinhole import look_at_T_cb, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CameraIntrinsics,
    RobustKernel,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.models.hand_spec import load_hand_spec
from dex_hand_eye_calib.models.pose_planner import load_pose_library


def test_three_modes_synthetic_recovery() -> None:
    spec = load_hand_spec("revo3_right")
    poses_all = load_pose_library("revo3_right_zeros_24", spec)
    # Pick 10 diverse train poses + 2 holdout val poses spanning all 5 fingers & thumb
    poses = [poses_all[i] for i in (0, 2, 3, 5, 6, 7, 11, 13, 16, 18, 20, 22)]
    intr = CameraIntrinsics(width=480, height=360, fx=420.0, fy=420.0, cx=239.5, cy=179.5)

    T_cb_gt = look_at_T_cb(np.array([0.32, -0.04, 0.22]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
    T_bc_gt = T_cb_gt.inverse()

    rng = np.random.default_rng(123)
    dq_gt_deg = rng.uniform(-2.0, 2.0, size=spec.dof)
    dq_gt_rad = np.deg2rad(dq_gt_deg)

    rig = SimulatedCalibrationRig(spec, intr, T_bc_gt, dq_gt_rad, image_noise_std=0.8, depth_noise_m=0.0008, seed=123)
    obs_list = rig.generate_dataset(poses, include_depth=True)

    # Perturb initial extrinsics by ~5 mm and ~1.8 deg
    R_p, t_p = perturb_T_cb_around_pivot(
        T_cb_gt.R, T_cb_gt.t, np.array([0.003, -0.003, 0.004, 0.02, -0.018, 0.015]), spec.palm_pivot_base_m
    )
    T_bc_init = SE3Transform(R_p, t_p).inverse()

    with HandEyeCalibrationSolver(spec, intr) as slv:
        # Mode 1: Extrinsics-only (with known dq_0 + RGB-D depth residuals)
        res_ext = slv.solve(
            obs_list,
            T_base_camera_init=T_bc_init,
            dq_0_init_rad=dq_gt_rad,
            mode=CalibrationMode.EXTRINSICS_ONLY,
            config=SolverConfig(use_depth_residuals=True, depth_weight=0.15, run_ablations=False, verbose=False),
        )
        pos_err, rot_err = res_ext.T_base_camera.delta_to(T_bc_gt)
        assert pos_err < 1.2, f"Extrinsics-only pos err {pos_err:.3f} mm too high"
        assert rot_err < 0.35, f"Extrinsics-only rot err {rot_err:.3f} deg too high"

        # Mode 2: Zeros-only (with fixed ground-truth extrinsics + Tukey biweight)
        res_z = slv.solve(
            obs_list,
            T_base_camera_init=T_bc_gt,
            dq_0_init_rad=np.zeros(spec.dof),
            mode=CalibrationMode.ZEROS_ONLY,
            config=SolverConfig(robust_kernel=RobustKernel.TUKEY_BIWEIGHT, run_ablations=False, verbose=False),
        )
        assert res_z.train_after["fing_med_px"] < 0.75
        assert float(np.median(np.abs(res_z.dq_0_deg - dq_gt_deg))) < 0.45

        # Mode 3: Joint 6-DoF + 21-DoF (with RGB-D depth residuals locking Z-scale at 480x360)
        res_joint = slv.solve(
            obs_list,
            T_base_camera_init=T_bc_init,
            dq_0_init_rad=np.zeros(spec.dof),
            mode=CalibrationMode.JOINT_FULL,
            config=SolverConfig(use_depth_residuals=True, depth_weight=0.15, run_ablations=False, verbose=False),
        )
        pos_j, rot_j = res_joint.T_base_camera.delta_to(T_bc_gt)
        assert pos_j < 1.5, f"Joint pos err {pos_j:.3f} mm too high"
        assert rot_j < 0.5, f"Joint rot err {rot_j:.3f} deg too high"
        assert float(np.median(np.abs(res_joint.dq_0_deg - dq_gt_deg))) < 0.45
        assert res_joint.val_after is not None and res_joint.val_after["fing_med_px"] < 0.85
        assert res_joint.observability.palm_ext_condition_number < 1e4
