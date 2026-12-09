"""Declarative YAML specification for end-to-end multi-stage hand-eye & joint-zero pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

from dex_hand_eye_calib.core.types import CalibrationMode, RobustKernel
from dex_hand_eye_calib.pipeline.gates import QualityGateSpec

BUILTIN_PIPELINES_DIR = Path(__file__).resolve().parents[3] / "configs" / "pipelines"


def expand_path_str(val: str | Path | None, *, base_dir: Path | None = None) -> str | None:
    if val is None:
        return None
    s = str(val)
    if s.startswith("@stage:"):
        return s
    s = os.path.expandvars(s)
    p = Path(s).expanduser()
    if not p.is_absolute() and base_dir is not None:
        candidate = (base_dir / p).resolve()
        if candidate.exists():
            return str(candidate)
    return str(p)


@dataclass
class HandConfigSpec:
    spec: str = "revo3_right"
    model_override: str | None = None
    driver: str = "revo3_sdk"
    driver_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimRigConfigSpec:
    width: int = 640
    height: int = 480
    fx: float = 520.0
    fy: float = 520.0
    cam_pos_m: tuple[float, float, float] = (0.34, -0.05, 0.24)
    dq_gt_range_deg: float = 2.5
    init_perturbation_pos_m: tuple[float, float, float] = (0.004, -0.003, 0.005)
    init_perturbation_rot_rad: tuple[float, float, float] = (0.025, -0.02, 0.02)
    image_noise_std: float = 1.0
    depth_noise_m: float = 0.001
    include_depth: bool = False
    seed: int = 7
    max_poses: int = 12


@dataclass
class CaptureConfigSpec:
    """Data acquisition mode: 'reuse_dataset' | 'active' | 'passive' | 'sim'."""
    source: str = "reuse_dataset"
    dataset: str | None = None
    camera: str = "d405"
    camera_config: str | None = None
    camera_kwargs: dict[str, Any] = field(default_factory=dict)
    poses: str = "revo3_right_d405_8"
    min_clearance_mm: float = 5.0
    move_s: float = 1.2
    settle_s: float = 0.5
    avg_frames: int = 4
    sim: SimRigConfigSpec | None = None


@dataclass
class SolveConfigSpec:
    mode: CalibrationMode = CalibrationMode.EXTRINSICS_ONLY
    init_extrinsics: str | None = None
    init_zeros: str | None = None
    global_init: bool = False
    robust_kernel: RobustKernel = RobustKernel.TRUNCATED_HUBER
    use_depth: bool = False
    depth_weight: float = 0.15
    run_ablations: bool = True
    check_repeatability: bool = True
    verbose: bool = True


@dataclass
class CrossValConfigSpec:
    dataset: str
    camera_config: str | None = None
    extrinsics_ref: str = ""
    zeros_ref: str = ""
    baseline_extrinsics: str | None = None
    compare_stage: str | None = None
    render_grid: bool = True
    grid_cols: int = 6


@dataclass
class ExportTargetSpec:
    exporter: str
    target: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageSpec:
    id: str
    kind: str  # "calibrate" | "cross_validate" | "safety_check"
    description: str = ""
    enabled: bool = True
    capture: CaptureConfigSpec | None = None
    solve: SolveConfigSpec | None = None
    cross_val: CrossValConfigSpec | None = None
    gates: QualityGateSpec = field(default_factory=QualityGateSpec)
    enforce_gates: bool = True
    exports: list[ExportTargetSpec] = field(default_factory=list)


@dataclass
class PipelineSpec:
    name: str
    description: str
    hand: HandConfigSpec
    stages: list[StageSpec]
    out_root: str | None = None
    source_path: Path | None = None

    @classmethod
    def from_yaml(cls, path_or_name: str | Path) -> "PipelineSpec":
        p = Path(str(path_or_name)).expanduser()
        if not p.is_file():
            builtin = BUILTIN_PIPELINES_DIR / f"{path_or_name}.yaml"
            if builtin.is_file():
                p = builtin
            else:
                raise FileNotFoundError(f"Pipeline YAML not found: {path_or_name} (also checked {builtin})")
        p = p.resolve()
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        base_dir = p.parent

        hand_raw = raw.get("hand", {})
        hand = HandConfigSpec(
            spec=str(hand_raw.get("spec", "revo3_right")),
            model_override=expand_path_str(hand_raw.get("model_override"), base_dir=base_dir),
            driver=str(hand_raw.get("driver", "revo3_sdk")),
            driver_kwargs=dict(hand_raw.get("driver_kwargs", {})),
        )

        stages: list[StageSpec] = []
        for s_raw in raw.get("stages", []):
            sid = str(s_raw["id"])
            kind = str(s_raw.get("kind", "calibrate")).lower()

            cap_spec = None
            if "capture" in s_raw and s_raw["capture"] is not None:
                c = s_raw["capture"]
                sim_cfg = None
                if c.get("sim"):
                    sr = c["sim"]
                    sim_cfg = SimRigConfigSpec(
                        width=int(sr.get("width", 640)),
                        height=int(sr.get("height", 480)),
                        fx=float(sr.get("fx", 520.0)),
                        fy=float(sr.get("fy", 520.0)),
                        cam_pos_m=tuple(float(v) for v in sr.get("cam_pos_m", (0.34, -0.05, 0.24))),
                        dq_gt_range_deg=float(sr.get("dq_gt_range_deg", 2.5)),
                        init_perturbation_pos_m=tuple(float(v) for v in sr.get("init_perturbation_pos_m", (0.004, -0.003, 0.005))),
                        init_perturbation_rot_rad=tuple(float(v) for v in sr.get("init_perturbation_rot_rad", (0.025, -0.02, 0.02))),
                        image_noise_std=float(sr.get("image_noise_std", 1.0)),
                        depth_noise_m=float(sr.get("depth_noise_m", 0.001)),
                        include_depth=bool(sr.get("include_depth", False)),
                        seed=int(sr.get("seed", 7)),
                        max_poses=int(sr.get("max_poses", 12)),
                    )
                cap_spec = CaptureConfigSpec(
                    source=str(c.get("source", "reuse_dataset")),
                    dataset=expand_path_str(c.get("dataset"), base_dir=base_dir),
                    camera=str(c.get("camera", "d405")),
                    camera_config=expand_path_str(c.get("camera_config"), base_dir=base_dir),
                    camera_kwargs=dict(c.get("camera_kwargs", {})),
                    poses=str(c.get("poses", "revo3_right_d405_8")),
                    min_clearance_mm=float(c.get("min_clearance_mm", 5.0)),
                    move_s=float(c.get("move_s", 1.2)),
                    settle_s=float(c.get("settle_s", 0.5)),
                    avg_frames=int(c.get("avg_frames", 4)),
                    sim=sim_cfg,
                )

            slv_spec = None
            if "solve" in s_raw and s_raw["solve"] is not None:
                sv = s_raw["solve"]
                slv_spec = SolveConfigSpec(
                    mode=CalibrationMode(str(sv.get("mode", "extrinsics_only"))),
                    init_extrinsics=expand_path_str(sv.get("init_extrinsics"), base_dir=base_dir),
                    init_zeros=expand_path_str(sv.get("init_zeros"), base_dir=base_dir),
                    global_init=bool(sv.get("global_init", False)),
                    robust_kernel=RobustKernel(str(sv.get("robust_kernel", "truncated_huber"))),
                    use_depth=bool(sv.get("use_depth", False)),
                    depth_weight=float(sv.get("depth_weight", 0.15)),
                    run_ablations=bool(sv.get("run_ablations", True)),
                    check_repeatability=bool(sv.get("check_repeatability", True)),
                    verbose=bool(sv.get("verbose", True)),
                )

            cv_spec = None
            if "cross_val" in s_raw and s_raw["cross_val"] is not None:
                cv = s_raw["cross_val"]
                cv_spec = CrossValConfigSpec(
                    dataset=expand_path_str(cv["dataset"], base_dir=base_dir) or "",
                    camera_config=expand_path_str(cv.get("camera_config"), base_dir=base_dir),
                    extrinsics_ref=expand_path_str(cv.get("extrinsics_ref", ""), base_dir=base_dir) or "",
                    zeros_ref=expand_path_str(cv.get("zeros_ref", ""), base_dir=base_dir) or "",
                    baseline_extrinsics=expand_path_str(cv.get("baseline_extrinsics"), base_dir=base_dir),
                    compare_stage=cv.get("compare_stage"),
                    render_grid=bool(cv.get("render_grid", True)),
                    grid_cols=int(cv.get("grid_cols", 6)),
                )

            exports = [
                ExportTargetSpec(
                    exporter=str(e["exporter"]),
                    target=expand_path_str(e["target"], base_dir=base_dir) or str(e["target"]),
                    options=dict(e.get("options", {})),
                )
                for e in s_raw.get("exports", [])
            ]

            stages.append(
                StageSpec(
                    id=sid,
                    kind=kind,
                    description=str(s_raw.get("description", "")),
                    enabled=bool(s_raw.get("enabled", True)),
                    capture=cap_spec,
                    solve=slv_spec,
                    cross_val=cv_spec,
                    gates=QualityGateSpec.from_dict(s_raw.get("gates")),
                    enforce_gates=bool(s_raw.get("enforce_gates", True)),
                    exports=exports,
                )
            )

        return cls(
            name=str(raw.get("name", p.stem)),
            description=str(raw.get("description", "")),
            hand=hand,
            stages=stages,
            out_root=expand_path_str(raw.get("out_root"), base_dir=base_dir),
            source_path=p,
        )
