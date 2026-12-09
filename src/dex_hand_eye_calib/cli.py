"""Unified CLI for dex_hand_eye_calib (check-safety, capture, solve, closed-loop, intrinsics, bake-mjcf, sim-verify, pipeline, gui, host)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

from dex_hand_eye_calib.core.active_nbv import (
    ClosedLoopConfig,
    FastFisherBank,
    build_default_seed_and_val_poses,
    build_safe_candidate_pool,
    capture_hardware_pose_batch,
    render_convergence_plot,
    run_simulated_closed_loop,
    select_next_best_poses,
)
from dex_hand_eye_calib.core.intrinsics import calibrate_intrinsics_from_directory
from dex_hand_eye_calib.core.multiview import MultiViewCalibrationSolver
from dex_hand_eye_calib.core.pinhole import look_at_T_cb, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver, downsample_observations_2x
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CameraIntrinsics,
    PoseObservation,
    RobustKernel,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.camera_base import CameraSource
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.io.dataset import (
    load_dataset,
    load_extrinsics_any,
    load_joint_zeros_any,
    save_dataset,
)
from dex_hand_eye_calib.io.mjcf_exporter import bake_joint_zeros_into_mjcf
from dex_hand_eye_calib.io.report import (
    format_summary_table,
    generate_before_after_grids,
    save_calibration_report,
)
from dex_hand_eye_calib.models.hand_spec import HandModelSpec, load_hand_spec
from dex_hand_eye_calib.models.pose_planner import load_pose_library
from dex_hand_eye_calib.models.safety import HandSafetyChecker
from dex_hand_eye_calib.pipeline import (
    CalibrationPipeline,
    create_camera,
    create_hand_driver,
    list_plugins,
)


def _build_camera(camera_type: str, camera_config: Path | None) -> CameraSource:
    return create_camera(camera_type, camera_config=camera_config)


def _cmd_check_safety(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    poses = load_pose_library(args.poses, hand_spec)
    checker = HandSafetyChecker(hand_spec)
    rep = checker.verify_sequence(
        [(p.name, p.q_cad_rad) for p in poses],
        min_finger_clearance_mm=args.min_clearance_mm,
    )
    if rep.passed:
        print(
            f"[safety] PASSED {len(poses)} poses for {hand_spec.name}: "
            f"min finger clearance = {rep.min_finger_clearance_mm:.2f} mm ({rep.worst_pair})"
        )
        return 0
    print(f"[safety] FAILED with {len(rep.issues)} issues (min clearance = {rep.min_finger_clearance_mm:.2f} mm):")
    for iss in rep.issues[:25]:
        print(f"  ! {iss}")
    return 2


def _cmd_solve(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    obs_list, ds_meta = load_dataset(args.dataset, hand_spec, camera_config=args.camera_config)
    T_bc_init = load_extrinsics_any(args.init_extrinsics) if args.init_extrinsics else None
    dq_init = load_joint_zeros_any(args.init_zeros, hand_spec)[0] if args.init_zeros else np.zeros(hand_spec.dof)

    mode = CalibrationMode(args.mode)
    cfg = SolverConfig(
        robust_kernel=RobustKernel(args.kernel),
        use_depth_residuals=bool(args.use_depth),
        depth_weight=float(args.depth_weight) if args.use_depth else 0.0,
        force_coarse_init=bool(args.global_init),
        run_ablations=not bool(args.no_ablations),
        verbose=True,
    )
    out_dir = Path(args.out).resolve() if args.out else Path(args.dataset).resolve() / f"calib_out_{mode.value}"

    with HandEyeCalibrationSolver(hand_spec, obs_list[0].frame.intrinsics) as solver:
        result = solver.solve(
            obs_list,
            T_base_camera_init=T_bc_init,
            dq_0_init_rad=dq_init,
            mode=mode,
            config=cfg,
        )
        rect_obs = solver.rectify_observations(obs_list)
        T_ref = T_bc_init if T_bc_init is not None else result.T_base_camera
        overlays = generate_before_after_grids(
            solver.engine, rect_obs, out_dir, T_ref, dq_init, result.T_base_camera, result.dq_0_rad
        )

    paths = save_calibration_report(out_dir, result, hand_spec, overlay_paths=overlays)
    print(format_summary_table(result, hand_spec))
    print(f"Saved YAML   : {paths['yaml']}")
    print(f"Saved JSON   : {paths['json']}")
    for k, v in overlays.items():
        print(f"Saved visual : {k} -> {v}")
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    cam = _build_camera(args.camera, args.camera_config)
    hand = create_hand_driver(args.driver, hand_spec, port=args.port, serial=args.serial)
    if hand is None:
        raise RuntimeError(f"Capture requires a real hand driver, got --driver {args.driver!r}")
    out_dir = Path(args.out).resolve() if args.out else Path.cwd() / f"calib_capture_{args.camera}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if args.active and not args.yes_move_hand:
        raise RuntimeError("Refusing ACTIVE motor motion without explicit --yes-move-hand authorization flag.")

    dq_init = load_joint_zeros_any(args.init_zeros, hand_spec)[0] if args.init_zeros else np.zeros(hand_spec.dof)

    obs_list: list[PoseObservation] = []
    cam_info = cam.open()
    try:
        hand_info = hand.connect(active=bool(args.active))
        if not args.active:
            q_meas, q_std, max_curr = hand.sample_averaged_raw_qpos(num_samples=12)
            frame = cam.capture_averaged(num_frames=args.avg_frames, flush_frames=3)
            obs_list.append(
                PoseObservation(
                    name="00_passive_pose",
                    split="train",
                    frame=frame,
                    q_meas_raw_rad=q_meas,
                    meta={"q_std_deg": round(q_std, 4), "max_curr_a": round(max_curr, 4)},
                )
            )
            print(f"[capture] Passive snapshot captured | q_std={q_std:.3f}deg | luma={frame.gray.mean():.1f}")
        else:
            poses = load_pose_library(args.poses, hand_spec)
            checker = HandSafetyChecker(hand_spec)
            rep = checker.verify_sequence([(p.name, p.q_cad_rad) for p in poses], min_finger_clearance_mm=5.0)
            if not rep.passed:
                raise RuntimeError(f"Pre-flight safety check FAILED ({len(rep.issues)} issues): {rep.issues[:3]}")

            open_pose = hand_spec.open_pose_rad if hand_spec.open_pose_rad is not None else np.zeros(hand_spec.dof)
            hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_init, duration_s=1.2)
            time.sleep(0.3)

            for idx, pose in enumerate(poses):
                print(f"[capture] [{idx + 1:02d}/{len(poses)}] moving smoothly to {pose.name} [{pose.split}]...", flush=True)
                hand.smoothstep_to_cad(pose.q_cad_rad, dq_0_rad=dq_init, duration_s=args.move_s)
                time.sleep(args.settle_s)
                hand.wait_until_settled()
                q_meas, q_std, max_curr = hand.sample_averaged_raw_qpos(num_samples=12)
                frame = cam.capture_averaged(num_frames=args.avg_frames, flush_frames=2)
                obs_list.append(
                    PoseObservation(
                        name=pose.name,
                        split=pose.split,
                        frame=frame,
                        q_meas_raw_rad=q_meas,
                        q_cmd_cad_rad=pose.q_cad_rad,
                        meta={"q_std_deg": round(q_std, 4), "max_curr_a": round(max_curr, 4)},
                    )
                )
            hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_init, duration_s=1.4)
            time.sleep(0.25)

        ds_path = save_dataset(out_dir, obs_list, hand_spec, camera_info=cam_info, hand_info=hand_info)
        print(f"[capture] Saved dataset -> {ds_path}")
        return 0
    finally:
        hand.close()
        cam.close()


def _cmd_sim_verify(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    poses = load_pose_library(args.poses, hand_spec)
    intr = CameraIntrinsics(width=640, height=480, fx=520.0, fy=520.0, cx=319.5, cy=239.5)

    from dex_hand_eye_calib.core.pinhole import look_at_T_cb

    T_cb_gt = look_at_T_cb(
        np.array([0.34, -0.05, 0.24]), hand_spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0])
    )
    T_bc_gt = T_cb_gt.inverse()
    rng = np.random.default_rng(7)
    dq_gt_deg = rng.uniform(-2.5, 2.5, size=hand_spec.dof)
    dq_gt_rad = np.deg2rad(dq_gt_deg)

    rig = SimulatedCalibrationRig(hand_spec, intr, T_bc_gt, dq_gt_rad, image_noise_std=1.0, depth_noise_m=0.001)
    obs_list = rig.generate_dataset(poses[:10], include_depth=True)

    # Perturb initial extrinsics by ~5 mm and ~2 deg
    R_p, t_p = perturb_T_cb_around_pivot(
        T_cb_gt.R, T_cb_gt.t, np.array([0.004, -0.003, 0.005, 0.025, -0.02, 0.02]), hand_spec.palm_pivot_base_m
    )
    T_bc_init = SE3Transform(R_p, t_p).inverse()

    with HandEyeCalibrationSolver(hand_spec, intr) as slv:
        res = slv.solve(
            obs_list,
            T_base_camera_init=T_bc_init,
            dq_0_init_rad=np.zeros(hand_spec.dof),
            mode=CalibrationMode.JOINT_FULL,
            config=SolverConfig(run_ablations=False, verbose=True),
        )

    pos_err_mm, rot_err_deg = res.T_base_camera.delta_to(T_bc_gt)
    dq_err_deg = np.abs(res.dq_0_deg - dq_gt_deg)
    print(format_summary_table(res, hand_spec))
    print(
        f"[sim-verify] Ground-truth recovery error: pos={pos_err_mm:.3f} mm, rot={rot_err_deg:.3f} deg, "
        f"dq_0 mean={dq_err_deg.mean():.3f} deg, max={dq_err_deg.max():.3f} deg"
    )
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from dex_hand_eye_calib.gui.studio_app import CalibrationStudioApp

    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    cam = _build_camera(args.camera, args.camera_config)
    hand = None if args.no_hand else create_hand_driver(args.driver, hand_spec, port=args.port, serial=args.serial)
    T_bc_init = load_extrinsics_any(args.init_extrinsics) if args.init_extrinsics else None
    dq_0 = load_joint_zeros_any(args.init_zeros, hand_spec)[0] if args.init_zeros else None
    presets = load_pose_library(args.poses, hand_spec) if args.poses else []
    app = CalibrationStudioApp(
        hand_spec, cam, hand_driver=hand, T_bc_init=T_bc_init, dq_0_rad=dq_0, presets=presets,
        out_dir=Path(args.out) if args.out else None,
    )
    app.run()
    return 0


def _cmd_host(args: argparse.Namespace) -> int:
    from dex_hand_eye_calib.host import run_host_server

    run_host_server(
        host=args.host,
        port=args.port,
        hand_name=args.hand,
        init_extrinsics=args.init_extrinsics,
        init_zeros=args.init_zeros,
        auto_camera=args.camera,
        auto_camera_config=str(args.camera_config) if args.camera_config else None,
        auto_dataset=str(args.dataset) if args.dataset else None,
        auto_open_browser=not bool(args.no_browser),
    )
    return 0


def _cmd_pipeline_run(args: argparse.Namespace) -> int:
    pipe = CalibrationPipeline.from_yaml(args.config)
    stage_filter = set(args.stage) if args.stage else None
    report = pipe.run(
        out_root=args.out,
        active_authorized=bool(args.yes_move_hand),
        dry_run_export=bool(args.dry_run_export),
        stage_filter=stage_filter,
    )
    print("\n" + "=" * 92)
    print(f"Pipeline '{report.pipeline_name}' finished | passed={report.passed}")
    for sid, art in report.stages.items():
        print(f"  - {sid:28s} [{art.kind:14s}] : {art.status.upper()} ({art.elapsed_s:.1f}s)")
    print(f"Summary YAML : {report.summary_yaml}")
    print(f"Summary JSON : {report.summary_json}")
    print("=" * 92)
    return 0 if report.passed else 2


def _cmd_pipeline_validate(args: argparse.Namespace) -> int:
    pipe = CalibrationPipeline.from_yaml(args.config)
    errors = pipe.validate()
    if not errors:
        print(f"[pipeline] VALID: {pipe.spec.name} ({len(pipe.spec.stages)} stages, hand={pipe.hand_spec.name})")
        for idx, st in enumerate(pipe.spec.stages):
            print(f"  [{idx + 1}] {st.id} ({st.kind}) enabled={st.enabled}")
        return 0
    print(f"[pipeline] INVALID ({len(errors)} error(s)):")
    for err in errors:
        print(f"  ! {err}")
    return 2


def _cmd_pipeline_list_plugins(args: argparse.Namespace) -> int:
    plugins = list_plugins()
    for category, names in plugins.items():
        print(f"{category}: {', '.join(names)}")
    return 0


def _cmd_intrinsics(args: argparse.Namespace) -> int:
    report = calibrate_intrinsics_from_directory(
        args.images_dir,
        cols=args.cols,
        rows=args.rows,
        square_mm=args.square_mm,
        outlier_rmse_thresh_px=args.outlier_thresh_px,
        out_yaml=args.out,
    )
    intr = report.intrinsics
    print(
        f"[intrinsics] Calibrated {intr.width}x{intr.height} across {report.num_images_used} views "
        f"(pruned {report.num_images_pruned}) | RMS={report.rms_px:.4f} px (median={report.median_error_px:.4f} px)"
    )
    print(f"  fx={intr.fx:.3f}, fy={intr.fy:.3f}, cx={intr.cx:.3f}, cy={intr.cy:.3f}")
    print(f"  dist_coeffs={list(np.round(intr.dist_array(), 6))}")
    if args.out:
        print(f"  Saved YAML -> {Path(args.out).resolve()}")
    return 0


def _cmd_bake_mjcf(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    dq_rad, meta = load_joint_zeros_any(args.zeros, hand_spec)
    src_xml = Path(args.source_xml).resolve() if args.source_xml else hand_spec.model_path
    summary = bake_joint_zeros_into_mjcf(
        src_xml,
        hand_spec.canonical_joint_names,
        dq_rad,
        args.out,
        standalone=bool(args.standalone),
        verify_equivalence=not bool(args.no_verify),
    )
    print(
        f"[bake-mjcf] Exported calibrated MJCF -> {summary['target_xml']} "
        f"(joints={summary['joints_updated']}, tendons={summary['tendons_updated']}, actuators={summary['actuators_updated']})"
    )
    if "equivalence_check" in summary:
        eq = summary["equivalence_check"]
        print(
            f"  FK & dynamics equivalence: PASSED={eq['passed']} | "
            f"max_xpos_err={eq['max_xpos_err_m']:.2e} m | max_act_err={eq['max_actuator_force_err']:.2e}"
        )
    return 0


def _cmd_closed_loop(args: argparse.Namespace) -> int:
    hand_spec = load_hand_spec(args.hand, model_override=args.model)
    cl_cfg = ClosedLoopConfig(
        optimize_joints=(args.mode != "extrinsics_only"),
        max_rounds=args.max_rounds,
        min_rounds=args.min_rounds,
        batch_size=args.batch_size,
        thumb_priority=args.thumb_priority,
        depth_weight=args.depth_weight,
        move_s=args.move_s,
        settle_s=args.settle_s,
        avg_frames=args.avg_frames,
        global_init=bool(args.global_init),
        verbose=True,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else Path.cwd() / f"closed_loop_{hand_spec.name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.sim:
        rng = np.random.default_rng(42)
        dq_gt_deg = rng.uniform(-2.5, 2.5, size=hand_spec.dof)
        dq_gt_rad = np.deg2rad(dq_gt_deg)
        cam_specs = [
            ("sim_cam0", CameraIntrinsics(640, 480, 520.0, 520.0, 319.5, 239.5), np.array([0.33, -0.05, 0.23]), True),
        ]
        if args.num_sim_cams >= 2:
            cam_specs.append(
                ("sim_cam1", CameraIntrinsics(640, 480, 460.0, 460.0, 319.5, 239.5), np.array([0.24, 0.08, 0.14]), True)
            )
        rigs: list[SimulatedCalibrationRig] = []
        T_gts: list[SE3Transform] = []
        T_inits: list[SE3Transform] = []
        for idx, (_, intr, eye, _) in enumerate(cam_specs):
            T_cb_gt = look_at_T_cb(eye, hand_spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
            T_bc_gt = T_cb_gt.inverse()
            T_gts.append(T_bc_gt)
            rigs.append(
                SimulatedCalibrationRig(hand_spec, intr, T_bc_gt, dq_gt_rad, image_noise_std=1.0, depth_noise_m=0.0008, seed=42 + idx)
            )
            Rp, tp = perturb_T_cb_around_pivot(
                T_cb_gt.R, T_cb_gt.t, np.array([0.004, -0.003, 0.005, 0.022, -0.018, 0.015]), hand_spec.palm_pivot_base_m
            )
            T_inits.append(SE3Transform(Rp, tp).inverse())

        mv_res, history, obs_by_cam = run_simulated_closed_loop(
            hand_spec,
            rigs,
            T_bc_inits=T_inits,
            camera_ids=[c[0] for c in cam_specs],
            include_depth=[c[3] for c in cam_specs],
            num_seed=args.num_seed,
            num_val=args.num_val,
            cl_config=cl_cfg,
        )
        conv_plot = render_convergence_plot(history, out_dir / "convergence_curve.png")
        (out_dir / "closed_loop_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        for ci, res_c in enumerate(mv_res.per_camera_results):
            c_dir = out_dir / mv_res.camera_ids[ci]
            save_calibration_report(c_dir, res_c, hand_spec, overlay_paths={"convergence_curve": conv_plot})
            pos_e, rot_e = res_c.T_base_camera.delta_to(T_gts[ci])
            print(format_summary_table(res_c, hand_spec))
            print(f"[{mv_res.camera_ids[ci]}] GT extrinsics err: pos={pos_e:.3f} mm, rot={rot_e:.4f} deg")
        dq_err = np.abs(mv_res.dq_0_deg - dq_gt_deg)
        print(f"[closed-loop-sim] GT dq_0 recovery: mean={dq_err.mean():.3f} deg, max={dq_err.max():.3f} deg")
        print(f"[closed-loop-sim] Convergence plot -> {conv_plot}")
        return 0

    # Real-hardware closed-loop active NBV execution
    if not args.yes_move_hand:
        raise RuntimeError("Refusing ACTIVE closed-loop motor motion without explicit --yes-move-hand flag.")
    checker = HandSafetyChecker(hand_spec)
    cand_pool = build_safe_candidate_pool(hand_spec, checker)
    seed_poses, val_poses = build_default_seed_and_val_poses(
        hand_spec, checker, num_seed=args.num_seed, num_val=args.num_val
    )
    used_names: set[str] = {n.split("_", 2)[-1] for n, _ in (seed_poses + val_poses)}

    cam_names = [c.strip() for c in str(args.camera).split(",") if c.strip()]
    cams = [(f"{cn}_{i}", _build_camera(cn, args.camera_config if i == 0 else None)) for i, cn in enumerate(cam_names)]
    hand = create_hand_driver(args.driver, hand_spec, port=args.port, serial=args.serial)
    if hand is None:
        raise RuntimeError("Closed-loop hardware mode requires a valid --driver.")

    dq_cur = load_joint_zeros_any(args.init_zeros, hand_spec)[0] if args.init_zeros else np.zeros(hand_spec.dof)
    dq_ref = dq_cur.copy()
    T_init_0 = load_extrinsics_any(args.init_extrinsics) if args.init_extrinsics else None

    cam_infos = [c.open() for _, c in cams]
    try:
        hand_info = hand.connect(active=True)
        open_q = hand_spec.open_pose_rad if hand_spec.open_pose_rad is not None else np.zeros(hand_spec.dof)
        hand.smoothstep_to_cad(open_q, dq_0_rad=dq_cur, duration_s=1.2)
        time.sleep(0.25)

        val_by_cam, _ = capture_hardware_pose_batch(
            hand, cams, checker, hand_spec, val_poses,
            split="val", dq_cur_rad=dq_cur, move_s=cl_cfg.move_s, settle_s=cl_cfg.settle_s, avg_frames=cl_cfg.avg_frames,
        )
        train_by_cam, _ = capture_hardware_pose_batch(
            hand, cams, checker, hand_spec, seed_poses,
            split="train", dq_cur_rad=dq_cur, move_s=cl_cfg.move_s, settle_s=cl_cfg.settle_s, avg_frames=cl_cfg.avg_frames,
        )

        intrs = [tr[0].frame.intrinsics for tr in train_by_cam]
        has_dep = [any(o.frame.depth_m is not None for o in tr) for tr in train_by_cam]
        T_cur_list: list[SE3Transform | None] = [None if cl_cfg.global_init else (T_init_0 if i == 0 else None) for i in range(len(cams))]
        history = []

        with (
            MultiViewCalibrationSolver(hand_spec, intrs, camera_ids=[lbl for lbl, _ in cams]) as mv_solver,
            FastFisherBank(hand_spec, intrs, has_dep, depth_weight=cl_cfg.depth_weight) as fisher_bank,
        ):
            online_cfg = SolverConfig.for_intrinsics(
                float(np.mean([intr.fx for intr in intrs])),
                fast_online=True,
                use_depth=any(has_dep),
                depth_weight=cl_cfg.depth_weight,
                run_ablations=False,
                verbose=False,
            )
            for rnd in range(0, cl_cfg.max_rounds + 1):
                if rnd > 0:
                    assert all(t is not None for t in T_cur_list)
                    va_pf = [(r.val_after or r.train_after).get("per_finger", {}) for r in mv_res.per_camera_results]
                    tr_pf = [r.train_after.get("per_finger", {}) for r in mv_res.per_camera_results]
                    selected = select_next_best_poses(
                        hand_spec,
                        fisher_bank,
                        [t for t in T_cur_list if t is not None],
                        dq_cur,
                        [o.q_meas_raw_rad for o in train_by_cam[0]],
                        cand_pool,
                        used_names,
                        val_per_finger_list=va_pf,
                        train_per_finger_list=tr_pf,
                        optimize_joints=cl_cfg.optimize_joints,
                        batch_size=cl_cfg.batch_size,
                        thumb_priority=cl_cfg.thumb_priority,
                    )
                    if not selected:
                        break
                    batch_obs, _ = capture_hardware_pose_batch(
                        hand, cams, checker, hand_spec, [(n, q) for n, q, _, _ in selected],
                        split="train", dq_cur_rad=dq_cur, move_s=cl_cfg.move_s, settle_s=cl_cfg.settle_s, avg_frames=cl_cfg.avg_frames,
                    )
                    for ci in range(len(cams)):
                        train_by_cam[ci].extend(batch_obs[ci])
                    for n, _, _, _ in selected:
                        used_names.add(n)

                t0 = time.perf_counter()
                T_prev = [t for t in T_cur_list if t is not None]
                dq_prev = dq_cur.copy()
                obs_ds = [downsample_observations_2x(tr + va) for tr, va in zip(train_by_cam, val_by_cam)]
                mv_res = mv_solver.solve(obs_ds, T_base_camera_inits=T_cur_list, dq_0_init_rad=dq_cur, config=online_cfg)
                T_cur_list = [r.T_base_camera for r in mv_res.per_camera_results]
                dq_cur = mv_res.dq_0_rad.copy()
                dpos_mm = max(Ta.delta_to(Tb)[0] for Ta, Tb in zip(T_cur_list, T_prev)) if len(T_prev) == len(T_cur_list) else 0.0
                drot_deg = max(Ta.delta_to(Tb)[1] for Ta, Tb in zip(T_cur_list, T_prev)) if len(T_prev) == len(T_cur_list) else 0.0
                ddq_deg = np.rad2deg(np.abs(dq_cur - dq_prev))
                va_l = [r.val_after or r.train_after for r in mv_res.per_camera_results]
                tr_l = [r.train_after for r in mv_res.per_camera_results]
                h_entry = {
                    "round": rnd,
                    "num_train_poses": len(train_by_cam[0]),
                    "num_val_poses": len(val_by_cam[0]),
                    "solve_s": round(time.perf_counter() - t0, 2),
                    "train_palm_med_px": float(np.mean([t["palm_med_px"] for t in tr_l])),
                    "train_fing_med_px": float(np.mean([t["fing_med_px"] for t in tr_l])),
                    "val_palm_med_px": float(np.mean([v["palm_med_px"] for v in va_l])),
                    "val_fing_med_px": float(np.mean([v["fing_med_px"] for v in va_l])),
                    "cond_ext": float(max(r.observability.full_ext_condition_number for r in mv_res.per_camera_results)),
                    "cond_q_schur": float(mv_res.joint_schur_condition_number),
                    "max_dq_std_deg": float(np.max(mv_res.dq_0_std_deg)),
                    "mean_dq_std_deg": float(np.mean(mv_res.dq_0_std_deg)),
                    "step_dext_mm": round(float(dpos_mm), 3),
                    "step_dext_deg": round(float(drot_deg), 4),
                    "step_max_ddq_deg": round(float(np.max(ddq_deg)), 3),
                    "step_mean_ddq_deg": round(float(np.mean(ddq_deg)), 3),
                }
                history.append(h_entry)
                if (
                    rnd >= cl_cfg.min_rounds
                    and h_entry["step_max_ddq_deg"] <= cl_cfg.stop_ddq_deg
                    and h_entry["step_dext_mm"] <= cl_cfg.stop_dext_mm
                    and h_entry["max_dq_std_deg"] <= cl_cfg.stop_max_std_deg
                ):
                    break
    finally:
        hand.close()
        for _, c in cams:
            c.close()

    all_obs_by_cam = [tr + va for tr, va in zip(train_by_cam, val_by_cam)]
    intrs_full = [obs_c[0].frame.intrinsics for obs_c in all_obs_by_cam]
    with MultiViewCalibrationSolver(hand_spec, intrs_full, camera_ids=[lbl for lbl, _ in cams]) as mv_final:
        final_cfg = SolverConfig.for_intrinsics(
            float(np.mean([intr.fx for intr in intrs_full])),
            fast_online=False,
            use_depth=any(any(o.frame.depth_m is not None for o in oc) for oc in all_obs_by_cam),
            depth_weight=cl_cfg.depth_weight,
            verbose=True,
        )
        final_mv = mv_final.solve(
            all_obs_by_cam,
            T_base_camera_inits=T_cur_list,
            dq_0_init_rad=dq_cur,
            config=final_cfg,
            dq_0_before_eval_rad=dq_ref,
        )
        conv_plot = render_convergence_plot(history, out_dir / "convergence_curve.png")
        (out_dir / "closed_loop_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        for ci, (lbl, _) in enumerate(cams):
            c_dir = out_dir / lbl
            save_dataset(c_dir / "dataset", all_obs_by_cam[ci], hand_spec, camera_info=cam_infos[ci], hand_info=hand_info)
            res_c = final_mv.per_camera_results[ci]
            rect_c = mv_final.solvers[ci].rectify_observations(all_obs_by_cam[ci])
            ov = generate_before_after_grids(
                mv_final.solvers[ci].engine, rect_c, c_dir, res_c.T_base_camera, dq_ref, res_c.T_base_camera, res_c.dq_0_rad
            )
            ov["convergence_curve"] = conv_plot
            save_calibration_report(c_dir, res_c, hand_spec, overlay_paths=ov)
            print(format_summary_table(res_c, hand_spec))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hand-eye-calib", description="Dexterous hand-eye & joint-zero calibration toolkit.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_safe = sub.add_parser("check-safety", help="Verify pose library joint limits & MuJoCo self-collision clearance.")
    p_safe.add_argument("--hand", default="revo3_right")
    p_safe.add_argument("--model", type=Path, default=None)
    p_safe.add_argument("--poses", default="revo3_right_zeros_24")
    p_safe.add_argument("--min-clearance-mm", type=float, default=5.0)
    p_safe.set_defaults(func=_cmd_check_safety)

    p_cap = sub.add_parser("capture", help="Capture passive (default) or active multi-pose calibration dataset.")
    p_cap.add_argument("--hand", default="revo3_right")
    p_cap.add_argument("--driver", default="revo3_sdk", help="Registered hand driver name or 'module:factory'.")
    p_cap.add_argument("--model", type=Path, default=None)
    p_cap.add_argument("--camera", default="d405", help="Registered camera plugin name or 'module:factory'.")
    p_cap.add_argument("--camera-config", type=Path, default=None)
    p_cap.add_argument("--poses", default="revo3_right_d405_8")
    p_cap.add_argument("--init-zeros", type=Path, default=None)
    p_cap.add_argument("--port", default=None)
    p_cap.add_argument("--serial", default=None)
    p_cap.add_argument("--active", action="store_true", help="Enable active multi-pose motor stepping.")
    p_cap.add_argument("--yes-move-hand", action="store_true", help="Explicit confirmation required for --active.")
    p_cap.add_argument("--move-s", type=float, default=1.6)
    p_cap.add_argument("--settle-s", type=float, default=0.5)
    p_cap.add_argument("--avg-frames", type=int, default=8)
    p_cap.add_argument("--out", type=Path, default=None)
    p_cap.set_defaults(func=_cmd_capture)

    p_slv = sub.add_parser("solve", help="Solve extrinsics and/or joint zero offsets offline from dataset.json.")
    p_slv.add_argument("--dataset", type=Path, required=True)
    p_slv.add_argument("--hand", default="revo3_right")
    p_slv.add_argument("--model", type=Path, default=None)
    p_slv.add_argument("--camera-config", type=Path, default=None)
    p_slv.add_argument("--init-extrinsics", type=Path, default=None)
    p_slv.add_argument("--init-zeros", type=Path, default=None)
    p_slv.add_argument("--mode", default="joint_full", choices=[m.value for m in CalibrationMode])
    p_slv.add_argument("--kernel", default="truncated_huber", choices=[k.value for k in RobustKernel])
    p_slv.add_argument("--use-depth", action="store_true")
    p_slv.add_argument("--depth-weight", type=float, default=0.15)
    p_slv.add_argument("--global-init", action="store_true")
    p_slv.add_argument("--no-ablations", action="store_true")
    p_slv.add_argument("--out", type=Path, default=None)
    p_slv.set_defaults(func=_cmd_solve)

    p_pipe = sub.add_parser("pipeline", help="Run, validate, or inspect declarative multi-stage calibration pipelines.")
    pipe_sub = p_pipe.add_subparsers(dest="pipe_cmd", required=True)

    p_prun = pipe_sub.add_parser("run", help="Execute a declarative YAML calibration pipeline.")
    p_prun.add_argument("config", help="Path to pipeline YAML or built-in name (e.g. sim_end_to_end_demo).")
    p_prun.add_argument("--out", type=Path, default=None, help="Override output root directory.")
    p_prun.add_argument("--yes-move-hand", action="store_true", help="Explicitly authorize active motor motion stages.")
    p_prun.add_argument("--dry-run-export", action="store_true", help="Run all stages & gates without overwriting export targets.")
    p_prun.add_argument("--stage", action="append", default=None, help="Run only specific stage id(s) (repeatable).")
    p_prun.set_defaults(func=_cmd_pipeline_run)

    p_pval = pipe_sub.add_parser("validate", help="Statically validate a pipeline YAML without touching hardware.")
    p_pval.add_argument("config", help="Path to pipeline YAML or built-in name.")
    p_pval.set_defaults(func=_cmd_pipeline_validate)

    p_plist = pipe_sub.add_parser("list-plugins", help="List all registered camera, hand driver, and exporter plugins.")
    p_plist.set_defaults(func=_cmd_pipeline_list_plugins)

    p_sim = sub.add_parser("sim-verify", help="Run synthetic MuJoCo ground-truth closed-loop calibration benchmark.")
    p_sim.add_argument("--hand", default="revo3_right")
    p_sim.add_argument("--model", type=Path, default=None)
    p_sim.add_argument("--poses", default="revo3_right_zeros_24")
    p_sim.set_defaults(func=_cmd_sim_verify)

    p_cl = sub.add_parser("closed-loop", help="Run closed-loop A-optimal Next-Best-Pose active calibration (live or --sim).")
    p_cl.add_argument("--hand", default="revo3_right")
    p_cl.add_argument("--model", type=Path, default=None)
    p_cl.add_argument("--driver", default="revo3_sdk")
    p_cl.add_argument("--camera", default="d405", help="Camera plugin(s), comma-separated for multi-view (e.g. hikrobot,d405).")
    p_cl.add_argument("--camera-config", type=Path, default=None)
    p_cl.add_argument("--mode", default="joint_full", choices=["joint_full", "extrinsics_only"])
    p_cl.add_argument("--init-extrinsics", type=Path, default=None)
    p_cl.add_argument("--init-zeros", type=Path, default=None)
    p_cl.add_argument("--port", default=None)
    p_cl.add_argument("--serial", default=None)
    p_cl.add_argument("--max-rounds", type=int, default=3)
    p_cl.add_argument("--min-rounds", type=int, default=1)
    p_cl.add_argument("--batch-size", type=int, default=6)
    p_cl.add_argument("--num-seed", type=int, default=10)
    p_cl.add_argument("--num-val", type=int, default=4)
    p_cl.add_argument("--thumb-priority", type=float, default=2.4)
    p_cl.add_argument("--depth-weight", type=float, default=0.25)
    p_cl.add_argument("--move-s", type=float, default=0.95)
    p_cl.add_argument("--settle-s", type=float, default=0.22)
    p_cl.add_argument("--avg-frames", type=int, default=5)
    p_cl.add_argument("--global-init", action="store_true")
    p_cl.add_argument("--sim", action="store_true", help="Run hardware-free MuJoCo closed-loop active NBV benchmark.")
    p_cl.add_argument("--num-sim-cams", type=int, default=2, help="Number of simulated cameras when --sim is set.")
    p_cl.add_argument("--yes-move-hand", action="store_true", help="Explicit confirmation required for live motor motion.")
    p_cl.add_argument("--out", type=Path, default=None)
    p_cl.set_defaults(func=_cmd_closed_loop)

    p_intr = sub.add_parser("intrinsics", help="Calibrate pinhole camera intrinsics & distortion from chessboard images.")
    p_intr.add_argument("--images-dir", type=Path, required=True)
    p_intr.add_argument("--cols", type=int, default=11, help="Inner corners horizontally (default: 11).")
    p_intr.add_argument("--rows", type=int, default=8, help="Inner corners vertically (default: 8).")
    p_intr.add_argument("--square-mm", type=float, default=15.0, help="Square side length in mm (default: 15.0).")
    p_intr.add_argument("--outlier-thresh-px", type=float, default=0.85)
    p_intr.add_argument("--out", type=Path, default=None, help="Optional output camera YAML path.")
    p_intr.set_defaults(func=_cmd_intrinsics)

    p_bake = sub.add_parser("bake-mjcf", help="Bake calibrated joint zeros (dq_0) into a zero-compensated MuJoCo MJCF.")
    p_bake.add_argument("--hand", default="revo3_right")
    p_bake.add_argument("--model", type=Path, default=None)
    p_bake.add_argument("--source-xml", type=Path, default=None, help="Override input MJCF path (defaults to hand spec model).")
    p_bake.add_argument("--zeros", type=Path, required=True, help="Calibrated joint zeros YAML/JSON file.")
    p_bake.add_argument("--out", type=Path, required=True, help="Output calibrated MJCF XML path.")
    p_bake.add_argument("--standalone", action="store_true", help="Copy all referenced meshes/textures alongside output XML.")
    p_bake.add_argument("--no-verify", action="store_true", help="Skip automatic FK & dynamics equivalence verification.")
    p_bake.set_defaults(func=_cmd_bake_mjcf)

    p_gui = sub.add_parser("gui", help="Launch legacy Tkinter interactive studio GUI (passive default).")
    p_gui.add_argument("--hand", default="revo3_right")
    p_gui.add_argument("--driver", default="revo3_sdk")
    p_gui.add_argument("--model", type=Path, default=None)
    p_gui.add_argument("--camera", default="d405")
    p_gui.add_argument("--camera-config", type=Path, default=None)
    p_gui.add_argument("--init-extrinsics", type=Path, default=None)
    p_gui.add_argument("--init-zeros", type=Path, default=None)
    p_gui.add_argument("--poses", default="revo3_right_d405_8")
    p_gui.add_argument("--port", default=None)
    p_gui.add_argument("--serial", default=None)
    p_gui.add_argument("--no-hand", action="store_true")
    p_gui.add_argument("--out", type=Path, default=None)
    p_gui.set_defaults(func=_cmd_gui)

    p_host = sub.add_parser("host", help="Launch the modern Web/Desktop Host Workstation (上位机) with live CAD overlay.")
    p_host.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN access).")
    p_host.add_argument("--port", type=int, default=8765)
    p_host.add_argument("--hand", default="revo3_right")
    p_host.add_argument("--init-extrinsics", type=Path, default=None)
    p_host.add_argument("--init-zeros", type=Path, default=None)
    p_host.add_argument("--camera", default=None, help="Optional camera to connect on startup (d405|hikrobot|sim|offline).")
    p_host.add_argument("--camera-config", type=Path, default=None)
    p_host.add_argument("--dataset", type=Path, default=None, help="Dataset path when --camera offline.")
    p_host.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window.")
    p_host.set_defaults(func=_cmd_host)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
