"""End-to-end multi-stage calibration pipeline runner with artifact chaining & quality gates."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.pinhole import look_at_T_cb, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver
from dex_hand_eye_calib.core.types import (
    CalibrationResult,
    CameraIntrinsics,
    PoseObservation,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.io.dataset import (
    load_dataset,
    load_extrinsics_any,
    load_joint_zeros_any,
    save_dataset,
)
from dex_hand_eye_calib.io.report import (
    format_summary_table,
    generate_before_after_grids,
    render_overlay_bgr,
    save_calibration_report,
)
from dex_hand_eye_calib.models.hand_spec import HandModelSpec, load_hand_spec
from dex_hand_eye_calib.models.pose_planner import load_pose_library
from dex_hand_eye_calib.models.safety import HandSafetyChecker
from dex_hand_eye_calib.pipeline.gates import (
    GateEvaluation,
    evaluate_cross_val_gates,
    evaluate_quality_gates,
)
from dex_hand_eye_calib.pipeline.registry import (
    create_camera,
    create_hand_driver,
    list_plugins,
    run_exporter,
)
from dex_hand_eye_calib.pipeline.spec import (
    CaptureConfigSpec,
    PipelineSpec,
    StageSpec,
)


@dataclass
class StageArtifact:
    """Outputs produced by one executed pipeline stage (consumable by downstream stages via @stage:)."""
    stage_id: str
    kind: str
    out_dir: Path
    status: str  # "passed" | "gate_failed" | "skipped"
    dataset_path: Path | None = None
    result: CalibrationResult | None = None
    report_yaml: Path | None = None
    report_json: Path | None = None
    cross_val_metrics: dict[str, Any] | None = None
    gate_eval: GateEvaluation | None = None
    exports: list[dict[str, Any]] = field(default_factory=list)
    overlays: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage_id": self.stage_id,
            "kind": self.kind,
            "status": self.status,
            "elapsed_s": round(float(self.elapsed_s), 2),
            "out_dir": str(self.out_dir),
            "dataset_path": str(self.dataset_path) if self.dataset_path else None,
            "report_yaml": str(self.report_yaml) if self.report_yaml else None,
            "report_json": str(self.report_json) if self.report_json else None,
            "overlays": dict(self.overlays),
            "exports": list(self.exports),
        }
        if self.result is not None:
            out["mode"] = self.result.mode.value
            out["train_after"] = {k: v for k, v in self.result.train_after.items() if k != "per_pose"}
            if self.result.val_after:
                out["val_after"] = {k: v for k, v in self.result.val_after.items() if k != "per_pose"}
            out["observability"] = {
                "cond_palm": round(float(self.result.observability.palm_ext_condition_number), 2),
                "cond_ext": round(float(self.result.observability.full_ext_condition_number), 2),
                "cond_q_schur": round(float(self.result.observability.joint_schur_condition_number), 2),
                "ext_std_pos_mm": [round(float(v), 4) for v in self.result.observability.ext_std_pos_mm],
                "under_observed_joints": list(self.result.observability.under_observed_joints),
            }
        if self.cross_val_metrics is not None:
            out["cross_val"] = {k: v for k, v in self.cross_val_metrics.items() if k != "per_pose"}
        if self.gate_eval is not None:
            out["gates"] = self.gate_eval.to_dict()
        if self.extra:
            out["extra"] = self.extra
        return out


@dataclass
class PipelineRunReport:
    pipeline_name: str
    out_root: Path
    passed: bool
    stages: dict[str, StageArtifact]
    summary_yaml: Path
    summary_json: Path


class CalibrationPipeline:
    """Reusable, hardware-decoupled multi-stage calibration orchestrator.

    Supports declarative YAML specs or programmatic construction:
      - Stage artifact chaining: `@stage:<id>.dq_0`, `@stage:<id>.extrinsics`, `@stage:<id>.dataset`
      - Offline MuJoCo collision safety preflight
      - Active/passive hardware capture, dataset replay, or MuJoCo synthetic simulation
      - Quality-gate enforcement before atomic backed-up exports
    """

    def __init__(self, spec: PipelineSpec) -> None:
        self.spec = spec
        self.hand_spec: HandModelSpec = load_hand_spec(spec.hand.spec, model_override=spec.hand.model_override)

    @classmethod
    def from_yaml(cls, path_or_name: str | Path) -> "CalibrationPipeline":
        return cls(PipelineSpec.from_yaml(path_or_name))

    def validate(self) -> list[str]:
        """Static dry-run validation of pipeline graph, plugins, hand model, and pose libraries."""
        errors: list[str] = []
        plugins = list_plugins()
        seen_ids: set[str] = set()

        driver_key = self.spec.hand.driver.lower()
        if ":" not in driver_key and driver_key not in plugins["hand_drivers"]:
            errors.append(f"Unknown hand driver {self.spec.hand.driver!r}")

        def _check_ref(ref: str | None, stage_id: str, field_name: str) -> None:
            if not ref or not ref.startswith("@stage:"):
                return
            body = ref[len("@stage:") :]
            if "." not in body:
                errors.append(f"Stage {stage_id!r} {field_name}: invalid @stage ref {ref!r} (expected @stage:<id>.<attr>)")
                return
            dep_id, attr = body.split(".", 1)
            if dep_id not in seen_ids:
                errors.append(f"Stage {stage_id!r} {field_name}: references unknown/future stage {dep_id!r}")
            if attr not in ("dq_0", "extrinsics", "dataset"):
                errors.append(f"Stage {stage_id!r} {field_name}: unsupported artifact attribute {attr!r}")

        for st in self.spec.stages:
            if st.id in seen_ids:
                errors.append(f"Duplicate stage id: {st.id!r}")
            if st.kind not in ("calibrate", "cross_validate", "safety_check"):
                errors.append(f"Stage {st.id!r}: unsupported kind {st.kind!r}")
            if st.capture is not None:
                c = st.capture
                if st.kind == "calibrate":
                    if c.source not in ("reuse_dataset", "active", "passive", "sim"):
                        errors.append(f"Stage {st.id!r}: unsupported capture.source {c.source!r}")
                    if c.source in ("active", "passive"):
                        ck = c.camera.lower()
                        if ":" not in ck and ck not in plugins["cameras"]:
                            errors.append(f"Stage {st.id!r}: unknown camera plugin {c.camera!r}")
                    if c.source == "reuse_dataset":
                        _check_ref(c.dataset, st.id, "capture.dataset")
                        if not c.dataset:
                            errors.append(f"Stage {st.id!r}: capture.source='reuse_dataset' requires capture.dataset")
                if c.source in ("active", "sim") or st.kind == "safety_check":
                    try:
                        load_pose_library(c.poses, self.hand_spec)
                    except Exception as exc:
                        errors.append(f"Stage {st.id!r}: invalid pose library {c.poses!r}: {exc}")
            if st.solve is not None:
                _check_ref(st.solve.init_extrinsics, st.id, "solve.init_extrinsics")
                _check_ref(st.solve.init_zeros, st.id, "solve.init_zeros")
            if st.cross_val is not None:
                _check_ref(st.cross_val.dataset, st.id, "cross_val.dataset")
                _check_ref(st.cross_val.extrinsics_ref, st.id, "cross_val.extrinsics_ref")
                _check_ref(st.cross_val.zeros_ref, st.id, "cross_val.zeros_ref")
                _check_ref(st.cross_val.baseline_extrinsics, st.id, "cross_val.baseline_extrinsics")
            for exp in st.exports:
                ek = exp.exporter.lower()
                if ":" not in ek and ek not in plugins["exporters"]:
                    errors.append(f"Stage {st.id!r}: unknown exporter plugin {exp.exporter!r}")
            seen_ids.add(st.id)
        return errors

    def _resolve_extrinsics(
        self, ref: str | None, artifacts: dict[str, StageArtifact]
    ) -> SE3Transform | None:
        if not ref:
            return None
        if ref.startswith("@stage:"):
            dep_id, attr = ref[len("@stage:") :].split(".", 1)
            if attr != "extrinsics":
                raise ValueError(f"Expected '.extrinsics' ref, got {ref!r}")
            art = artifacts[dep_id]
            if art.result is None:
                raise RuntimeError(f"Stage {dep_id!r} produced no calibration result for {ref!r}")
            return art.result.T_base_camera
        return load_extrinsics_any(ref)

    def _resolve_zeros(
        self, ref: str | None, artifacts: dict[str, StageArtifact]
    ) -> np.ndarray:
        if not ref:
            return np.zeros(self.hand_spec.dof, dtype=np.float64)
        if ref.startswith("@stage:"):
            dep_id, attr = ref[len("@stage:") :].split(".", 1)
            if attr != "dq_0":
                raise ValueError(f"Expected '.dq_0' ref, got {ref!r}")
            art = artifacts[dep_id]
            if art.result is None:
                raise RuntimeError(f"Stage {dep_id!r} produced no calibration result for {ref!r}")
            return art.result.dq_0_rad.copy()
        dq_rad, _ = load_joint_zeros_any(ref, self.hand_spec)
        return dq_rad

    def _resolve_dataset_path(
        self, ref: str, artifacts: dict[str, StageArtifact]
    ) -> Path:
        if ref.startswith("@stage:"):
            dep_id, attr = ref[len("@stage:") :].split(".", 1)
            if attr != "dataset":
                raise ValueError(f"Expected '.dataset' ref, got {ref!r}")
            art = artifacts[dep_id]
            if art.dataset_path is None:
                raise RuntimeError(f"Stage {dep_id!r} produced no dataset for {ref!r}")
            return art.dataset_path
        return Path(ref).expanduser().resolve()

    def _acquire_observations(
        self,
        cap: CaptureConfigSpec,
        stage_dir: Path,
        *,
        dq_init_rad: np.ndarray,
        active_authorized: bool,
        artifacts: dict[str, StageArtifact],
    ) -> tuple[list[PoseObservation], Path | None, dict[str, Any]]:
        if cap.source == "reuse_dataset":
            assert cap.dataset is not None
            ds_path = self._resolve_dataset_path(cap.dataset, artifacts)
            cam_cfg = Path(cap.camera_config) if cap.camera_config else None
            obs, meta = load_dataset(ds_path, self.hand_spec, camera_config=cam_cfg)
            return obs, ds_path, {"source": "reuse_dataset", "meta_hand_info": meta.get("hand_info")}

        if cap.source == "sim":
            sim_cfg = cap.sim
            assert sim_cfg is not None, "capture.source='sim' requires capture.sim block"
            poses = load_pose_library(cap.poses, self.hand_spec)[: sim_cfg.max_poses]
            checker = HandSafetyChecker(self.hand_spec)
            rep = checker.verify_sequence(
                [(p.name, p.q_cad_rad) for p in poses],
                min_finger_clearance_mm=cap.min_clearance_mm,
            )
            if not rep.passed:
                raise RuntimeError(f"Sim preflight safety failed: {rep.issues[:3]}")

            intr = CameraIntrinsics(
                width=sim_cfg.width,
                height=sim_cfg.height,
                fx=sim_cfg.fx,
                fy=sim_cfg.fy,
                cx=(sim_cfg.width - 1) / 2.0,
                cy=(sim_cfg.height - 1) / 2.0,
            )
            T_cb_gt = look_at_T_cb(
                np.asarray(sim_cfg.cam_pos_m, dtype=np.float64),
                self.hand_spec.palm_pivot_base_m,
                np.array([0.0, 0.0, 1.0]),
            )
            T_bc_gt = T_cb_gt.inverse()
            rng = np.random.default_rng(sim_cfg.seed)
            dq_gt_deg = rng.uniform(-sim_cfg.dq_gt_range_deg, sim_cfg.dq_gt_range_deg, size=self.hand_spec.dof)
            dq_gt_rad = np.deg2rad(dq_gt_deg)

            rig = SimulatedCalibrationRig(
                self.hand_spec,
                intr,
                T_bc_gt,
                dq_gt_rad,
                image_noise_std=sim_cfg.image_noise_std,
                depth_noise_m=sim_cfg.depth_noise_m,
            )
            obs = rig.generate_dataset(poses, include_depth=sim_cfg.include_depth)
            ds_dir = stage_dir / "dataset"
            ds_path = save_dataset(
                ds_dir,
                obs,
                self.hand_spec,
                camera_info={"driver": "sim_mujoco", "width": intr.width, "height": intr.height},
                hand_info={"driver": "sim_mujoco", "serial": f"SIM_{self.hand_spec.name}"},
            )
            # Also generate perturbed initial extrinsics for testing
            dx6 = np.concatenate([
                np.asarray(sim_cfg.init_perturbation_pos_m, dtype=np.float64),
                np.asarray(sim_cfg.init_perturbation_rot_rad, dtype=np.float64),
            ])
            R_p, t_p = perturb_T_cb_around_pivot(T_cb_gt.R, T_cb_gt.t, dx6, self.hand_spec.palm_pivot_base_m)
            T_bc_perturbed = SE3Transform(R_p, t_p).inverse()
            return obs, ds_path, {
                "source": "sim",
                "sim_gt_T_bc": T_bc_gt,
                "sim_gt_dq_deg": dq_gt_deg,
                "sim_perturbed_init_T_bc": T_bc_perturbed,
            }

        # Live hardware capture ("passive" or "active")
        is_active = cap.source == "active"
        if is_active and not active_authorized:
            raise RuntimeError(
                "Pipeline stage requests ACTIVE hardware motor motion, but `active_authorized=False` "
                "(pass `--yes-move-hand` on CLI to explicitly authorize motor motion)."
            )

        cam_cfg = Path(cap.camera_config) if cap.camera_config else None
        cam = create_camera(cap.camera, camera_config=cam_cfg, **cap.camera_kwargs)
        hand = create_hand_driver(self.spec.hand.driver, self.hand_spec, **self.spec.hand.driver_kwargs)
        if hand is None:
            raise RuntimeError("Live capture requires a real hand driver, got driver='none'.")

        obs_list: list[PoseObservation] = []
        cam_info = cam.open()
        try:
            hand_info = hand.connect(active=is_active)
            if not is_active:
                q_meas, q_std, max_curr = hand.sample_averaged_raw_qpos(num_samples=12)
                frame = cam.capture_averaged(num_frames=cap.avg_frames, flush_frames=3)
                obs_list.append(
                    PoseObservation(
                        name="00_passive_pose",
                        split="train",
                        frame=frame,
                        q_meas_raw_rad=q_meas,
                        meta={"q_std_deg": round(q_std, 4), "max_curr_a": round(max_curr, 4)},
                    )
                )
            else:
                poses = load_pose_library(cap.poses, self.hand_spec)
                checker = HandSafetyChecker(self.hand_spec)
                rep = checker.verify_sequence(
                    [(p.name, p.q_cad_rad) for p in poses],
                    min_finger_clearance_mm=cap.min_clearance_mm,
                )
                if not rep.passed:
                    raise RuntimeError(f"Pre-flight safety check FAILED: {rep.issues[:3]}")

                open_pose = (
                    self.hand_spec.open_pose_rad
                    if self.hand_spec.open_pose_rad is not None
                    else np.zeros(self.hand_spec.dof)
                )
                hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_init_rad, duration_s=1.2)
                time.sleep(0.3)

                for idx, pose in enumerate(poses):
                    print(
                        f"[pipeline:capture] [{idx + 1:02d}/{len(poses)}] {pose.name} [{pose.split}]...",
                        flush=True,
                    )
                    hand.smoothstep_to_cad(pose.q_cad_rad, dq_0_rad=dq_init_rad, duration_s=cap.move_s)
                    time.sleep(cap.settle_s)
                    hand.wait_until_settled()
                    q_meas, q_std, max_curr = hand.sample_averaged_raw_qpos(num_samples=12)
                    frame = cam.capture_averaged(num_frames=cap.avg_frames, flush_frames=2)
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
                hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_init_rad, duration_s=1.4)
                time.sleep(0.25)

            ds_path = save_dataset(
                stage_dir / "dataset", obs_list, self.hand_spec, camera_info=cam_info, hand_info=hand_info
            )
            return obs_list, ds_path, {"source": cap.source, "camera_info": cam_info, "hand_info": hand_info}
        finally:
            hand.close()
            cam.close()

    def _run_safety_stage(self, st: StageSpec, stage_dir: Path) -> StageArtifact:
        t0 = time.perf_counter()
        assert st.capture is not None
        poses = load_pose_library(st.capture.poses, self.hand_spec)
        checker = HandSafetyChecker(self.hand_spec)
        rep = checker.verify_sequence(
            [(p.name, p.q_cad_rad) for p in poses],
            min_finger_clearance_mm=st.capture.min_clearance_mm,
        )
        status = "passed" if rep.passed else "gate_failed"
        print(
            f"[pipeline:{st.id}] safety_check {status.upper()} | poses={len(poses)} | "
            f"min_clearance={rep.min_finger_clearance_mm:.2f} mm ({rep.worst_pair})",
            flush=True,
        )
        if not rep.passed and st.enforce_gates:
            raise RuntimeError(f"Stage {st.id!r} safety_check FAILED: {rep.issues[:5]}")
        return StageArtifact(
            stage_id=st.id,
            kind=st.kind,
            out_dir=stage_dir,
            status=status,
            elapsed_s=time.perf_counter() - t0,
            extra={
                "num_poses": len(poses),
                "min_finger_clearance_mm": round(float(rep.min_finger_clearance_mm), 3),
                "worst_pair": rep.worst_pair,
                "issues": rep.issues[:10],
            },
        )

    def _run_calibrate_stage(
        self,
        st: StageSpec,
        stage_dir: Path,
        artifacts: dict[str, StageArtifact],
        *,
        active_authorized: bool,
        dry_run_export: bool,
    ) -> StageArtifact:
        t0 = time.perf_counter()
        assert st.capture is not None and st.solve is not None
        dq_init = self._resolve_zeros(st.solve.init_zeros, artifacts)
        T_bc_init = self._resolve_extrinsics(st.solve.init_extrinsics, artifacts)

        obs, ds_path, acq_meta = self._acquire_observations(
            st.capture,
            stage_dir,
            dq_init_rad=dq_init,
            active_authorized=active_authorized,
            artifacts=artifacts,
        )

        # In synthetic sim mode, default init extrinsics to the perturbed GT if none specified
        if T_bc_init is None and not st.solve.global_init and "sim_perturbed_init_T_bc" in acq_meta:
            T_bc_init = acq_meta["sim_perturbed_init_T_bc"]

        cfg = SolverConfig(
            robust_kernel=st.solve.robust_kernel,
            use_depth_residuals=st.solve.use_depth,
            depth_weight=st.solve.depth_weight if st.solve.use_depth else 0.0,
            force_coarse_init=st.solve.global_init,
            run_ablations=st.solve.run_ablations,
            verbose=st.solve.verbose,
        )

        with HandEyeCalibrationSolver(self.hand_spec, obs[0].frame.intrinsics) as solver:
            result = solver.solve(
                obs,
                T_base_camera_init=T_bc_init,
                dq_0_init_rad=dq_init,
                mode=st.solve.mode,
                config=cfg,
            )
            rect_obs = solver.rectify_observations(obs)
            T_ref = T_bc_init if T_bc_init is not None else result.T_base_camera
            overlays = generate_before_after_grids(
                solver.engine, rect_obs, stage_dir, T_ref, dq_init, result.T_base_camera, result.dq_0_rad
            )

        # Preserve hand serial if present in dataset metadata
        if isinstance(acq_meta.get("meta_hand_info"), dict) and acq_meta["meta_hand_info"].get("serial"):
            result.metadata["hand_serial"] = acq_meta["meta_hand_info"]["serial"]
        elif isinstance(acq_meta.get("hand_info"), dict) and acq_meta["hand_info"].get("serial"):
            result.metadata["hand_serial"] = acq_meta["hand_info"]["serial"]

        report_paths = save_calibration_report(stage_dir, result, self.hand_spec, overlay_paths=overlays)
        print(format_summary_table(result, self.hand_spec), flush=True)

        extra: dict[str, Any] = {}
        if "sim_gt_T_bc" in acq_meta:
            gt_pos_err, gt_rot_err = result.T_base_camera.delta_to(acq_meta["sim_gt_T_bc"])
            gt_dq_err = np.abs(result.dq_0_deg - acq_meta["sim_gt_dq_deg"])
            extra["sim_gt_recovery"] = {
                "pos_err_mm": round(float(gt_pos_err), 3),
                "rot_err_deg": round(float(gt_rot_err), 3),
                "dq_mean_err_deg": round(float(gt_dq_err.mean()), 3),
                "dq_max_err_deg": round(float(gt_dq_err.max()), 3),
            }
            print(
                f"[pipeline:{st.id}] sim GT recovery: pos={gt_pos_err:.3f}mm rot={gt_rot_err:.3f}deg "
                f"dq_mean={gt_dq_err.mean():.3f}deg",
                flush=True,
            )

        gate_eval = evaluate_quality_gates(result, st.gates)
        status = "passed" if gate_eval.passed else "gate_failed"
        print(
            f"[pipeline:{st.id}] quality gates: {status.upper()} "
            f"({len(gate_eval.checks) - len(gate_eval.failures)}/{len(gate_eval.checks)} passed)",
            flush=True,
        )
        for fail in gate_eval.failures:
            print(f"  [GATE FAIL] {fail.metric}: actual={fail.actual} > limit={fail.limit}", flush=True)

        export_records: list[dict[str, Any]] = []
        if st.exports:
            if not gate_eval.passed and st.enforce_gates:
                print(f"[pipeline:{st.id}] skipping {len(st.exports)} export(s) due to failed quality gates.", flush=True)
            elif dry_run_export:
                for exp in st.exports:
                    export_records.append(
                        {"exporter": exp.exporter, "target": exp.target, "status": "dry_run_skipped"}
                    )
            else:
                for exp in st.exports:
                    bak = run_exporter(exp.exporter, result, self.hand_spec, Path(exp.target), exp.options)
                    export_records.append(
                        {
                            "exporter": exp.exporter,
                            "target": exp.target,
                            "backup": str(bak) if bak else None,
                            "status": "exported",
                        }
                    )
                    print(f"[pipeline:{st.id}] exported ({exp.exporter}) -> {exp.target} (bak={bak})", flush=True)

        if not gate_eval.passed and st.enforce_gates:
            raise RuntimeError(
                f"Stage {st.id!r} failed quality gates: {[f.to_dict() for f in gate_eval.failures]}"
            )

        return StageArtifact(
            stage_id=st.id,
            kind=st.kind,
            out_dir=stage_dir,
            status=status,
            dataset_path=ds_path,
            result=result,
            report_yaml=report_paths["yaml"],
            report_json=report_paths["json"],
            gate_eval=gate_eval,
            exports=export_records,
            overlays={k: str(v) for k, v in overlays.items()},
            elapsed_s=time.perf_counter() - t0,
            extra=extra,
        )

    def _run_cross_val_stage(
        self, st: StageSpec, stage_dir: Path, artifacts: dict[str, StageArtifact]
    ) -> StageArtifact:
        t0 = time.perf_counter()
        assert st.cross_val is not None
        cv_cfg = st.cross_val
        ds_path = self._resolve_dataset_path(cv_cfg.dataset, artifacts)
        cam_cfg = Path(cv_cfg.camera_config) if cv_cfg.camera_config else None
        obs, _ = load_dataset(ds_path, self.hand_spec, camera_config=cam_cfg)

        T_eval = self._resolve_extrinsics(cv_cfg.extrinsics_ref, artifacts)
        assert T_eval is not None, f"Stage {st.id!r} cross_val requires extrinsics_ref"
        dq_eval = self._resolve_zeros(cv_cfg.zeros_ref, artifacts)
        T_base = self._resolve_extrinsics(cv_cfg.baseline_extrinsics, artifacts)

        overlays: dict[str, str] = {}
        with HandEyeCalibrationSolver(self.hand_spec, obs[0].frame.intrinsics) as solver:
            m_eval = solver.evaluate(obs, T_eval, dq_eval)
            m_base = solver.evaluate(obs, T_base, dq_eval) if T_base is not None else None

            if cv_cfg.render_grid and obs:
                rect_obs = solver.rectify_observations(obs)
                eng = solver.engine
                h, w = eng.h, eng.w
                ymin, ymax, xmin, xmax = h, 0, w, 0
                T_cb = T_eval.inverse()
                eng.set_camera_from_T_cb(T_cb.R, T_cb.t)
                for o in rect_obs:
                    seg, _ = eng.render_seg_depth(o.q_meas_raw_rad + dq_eval)
                    ys, xs = np.where(seg >= 0)
                    if ys.size:
                        ymin, ymax = min(ymin, int(ys.min())), max(ymax, int(ys.max()))
                        xmin, xmax = min(xmin, int(xs.min())), max(xmax, int(xs.max()))
                if ymax <= ymin or xmax <= xmin:
                    ymin, ymax, xmin, xmax = 0, h, 0, w
                else:
                    pad = int(round(0.06 * max(h, w)))
                    ymin, ymax = max(0, ymin - pad), min(h, ymax + pad)
                    xmin, xmax = max(0, xmin - pad), min(w, xmax + pad)
                tile_w = 400
                tile_h = max(120, int(round(tile_w * (ymax - ymin) / max(1, xmax - xmin))))

                tiles = []
                for idx, (o, pa) in enumerate(zip(rect_obs, m_eval["per_pose"])):
                    vis = render_overlay_bgr(
                        eng, o.frame, o.q_meas_raw_rad, dq_eval, T_eval,
                        T_bc_ref=T_base, dq_0_ref_rad=dq_eval if T_base is not None else None,
                        use_zero_corr=True, show_axes=False, show_tips=False,
                    )
                    crop = cv2.resize(vis[ymin:ymax, xmin:xmax], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(crop, (0, 0), (tile_w, 42), (15, 23, 42), -1)
                    cv2.putText(crop, f"{o.name}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                    if m_base is not None:
                        pb = m_base["per_pose"][idx]
                        subtitle = f"fing: {pb['fing_med_px']:.2f} -> {pa['fing_med_px']:.2f} px (palm {pa['palm_med_px']:.2f})"
                    else:
                        subtitle = f"fing: {pa['fing_med_px']:.2f} px | palm: {pa['palm_med_px']:.2f} px"
                    cv2.putText(crop, subtitle, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 250, 255), 1, cv2.LINE_AA)
                    tiles.append(crop)

                cols = min(cv_cfg.grid_cols, max(1, len(tiles)))
                rows = math.ceil(len(tiles) / cols)
                blank = np.full_like(tiles[0], 20)
                padded = tiles + [blank] * (rows * cols - len(tiles))
                grid = np.vstack([np.hstack(padded[r * cols : (r + 1) * cols]) for r in range(rows)])
                grid_path = stage_dir / "cross_val_grid.png"
                cv2.imwrite(str(grid_path), grid)
                overlays["cross_val_grid"] = str(grid_path)

        extra: dict[str, Any] = {}
        if m_base is not None:
            extra["baseline_palm_med_px"] = m_base["palm_med_px"]
            extra["baseline_fing_med_px"] = m_base["fing_med_px"]
        if cv_cfg.compare_stage and cv_cfg.compare_stage in artifacts:
            ref_res = artifacts[cv_cfg.compare_stage].result
            if ref_res is not None:
                dp, dr = T_eval.delta_to(ref_res.T_base_camera)
                extra["repeatability_vs_stage"] = {
                    "stage_id": cv_cfg.compare_stage,
                    "dpos_mm": round(float(dp), 3),
                    "drot_deg": round(float(dr), 3),
                }

        cv_json = stage_dir / "cross_val_metrics.json"
        cv_json.write_text(
            json.dumps({"eval": m_eval, "baseline": m_base, "extra": extra}, indent=2), encoding="utf-8"
        )

        gate_eval = evaluate_cross_val_gates(m_eval, st.gates)
        status = "passed" if gate_eval.passed else "gate_failed"
        print(
            f"[pipeline:{st.id}] cross_validate ({len(obs)} poses): palm={m_eval['palm_med_px']:.3f} px | "
            f"fing med={m_eval['fing_med_px']:.3f} px | gates={status.upper()}",
            flush=True,
        )
        if not gate_eval.passed and st.enforce_gates:
            raise RuntimeError(f"Stage {st.id!r} failed cross-validation gates: {[f.to_dict() for f in gate_eval.failures]}")

        return StageArtifact(
            stage_id=st.id,
            kind=st.kind,
            out_dir=stage_dir,
            status=status,
            dataset_path=ds_path,
            report_json=cv_json,
            cross_val_metrics=m_eval,
            gate_eval=gate_eval,
            overlays=overlays,
            elapsed_s=time.perf_counter() - t0,
            extra=extra,
        )

    def run(
        self,
        *,
        out_root: str | Path | None = None,
        active_authorized: bool = False,
        dry_run_export: bool = False,
        stage_filter: set[str] | None = None,
    ) -> PipelineRunReport:
        """Execute all enabled pipeline stages in topological order."""
        errors = self.validate()
        if errors:
            raise ValueError("Pipeline validation failed:\n  - " + "\n  - ".join(errors))

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if out_root is not None:
            root = Path(out_root).expanduser().resolve()
        elif self.spec.out_root:
            root = Path(self.spec.out_root).expanduser().resolve()
        else:
            root = Path.cwd() / f"pipeline_{self.spec.name}_{ts}"
        root.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, StageArtifact] = {}
        overall_passed = True

        for idx, st in enumerate(self.spec.stages):
            stage_dir = root / f"{idx:02d}_{st.id}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            if not st.enabled or (stage_filter is not None and st.id not in stage_filter):
                artifacts[st.id] = StageArtifact(
                    stage_id=st.id, kind=st.kind, out_dir=stage_dir, status="skipped"
                )
                continue

            print(f"\n========== PIPELINE STAGE [{idx + 1}/{len(self.spec.stages)}]: {st.id} ({st.kind}) ==========", flush=True)
            if st.kind == "safety_check":
                art = self._run_safety_stage(st, stage_dir)
            elif st.kind == "calibrate":
                art = self._run_calibrate_stage(
                    st, stage_dir, artifacts,
                    active_authorized=active_authorized,
                    dry_run_export=dry_run_export,
                )
            elif st.kind == "cross_validate":
                art = self._run_cross_val_stage(st, stage_dir, artifacts)
            else:
                raise ValueError(f"Unsupported stage kind: {st.kind}")

            artifacts[st.id] = art
            if art.status == "gate_failed":
                overall_passed = False

        summary = {
            "pipeline_name": self.spec.name,
            "description": self.spec.description,
            "hand": self.hand_spec.name,
            "executed_at": datetime.now().isoformat(timespec="seconds"),
            "out_root": str(root),
            "passed": overall_passed,
            "dry_run_export": bool(dry_run_export),
            "stages": [artifacts[st.id].to_summary_dict() for st in self.spec.stages],
        }
        sum_yaml = root / "pipeline_summary.yaml"
        sum_json = root / "pipeline_summary.json"
        sum_yaml.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
        sum_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        return PipelineRunReport(
            pipeline_name=self.spec.name,
            out_root=root,
            passed=overall_passed,
            stages=artifacts,
            summary_yaml=sum_yaml,
            summary_json=sum_json,
        )
