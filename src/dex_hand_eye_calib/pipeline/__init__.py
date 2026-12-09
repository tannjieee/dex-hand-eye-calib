"""Declarative multi-stage calibration pipeline, plugin registry, and quality gates."""
from dex_hand_eye_calib.pipeline.gates import (
    GateCheckItem,
    GateEvaluation,
    QualityGateSpec,
    evaluate_cross_val_gates,
    evaluate_quality_gates,
)
from dex_hand_eye_calib.pipeline.registry import (
    create_camera,
    create_hand_driver,
    list_plugins,
    register_camera,
    register_exporter,
    register_hand_driver,
    run_exporter,
)
from dex_hand_eye_calib.pipeline.runner import CalibrationPipeline, PipelineRunReport, StageArtifact
from dex_hand_eye_calib.pipeline.spec import (
    BUILTIN_PIPELINES_DIR,
    CaptureConfigSpec,
    CrossValConfigSpec,
    ExportTargetSpec,
    HandConfigSpec,
    PipelineSpec,
    SimRigConfigSpec,
    SolveConfigSpec,
    StageSpec,
)

__all__ = [
    "BUILTIN_PIPELINES_DIR",
    "CalibrationPipeline",
    "CaptureConfigSpec",
    "CrossValConfigSpec",
    "ExportTargetSpec",
    "GateCheckItem",
    "GateEvaluation",
    "HandConfigSpec",
    "PipelineRunReport",
    "PipelineSpec",
    "QualityGateSpec",
    "SimRigConfigSpec",
    "SolveConfigSpec",
    "StageArtifact",
    "StageSpec",
    "create_camera",
    "create_hand_driver",
    "evaluate_cross_val_gates",
    "evaluate_quality_gates",
    "list_plugins",
    "register_camera",
    "register_exporter",
    "register_hand_driver",
    "run_exporter",
]
