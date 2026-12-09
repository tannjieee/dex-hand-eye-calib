"""Dexterous Hand-Eye & Joint Zero-Offset Calibration Toolkit.

Unified SE(3) camera-to-hand extrinsics and N-DoF joint zero-offset (`dq_0`)
identification using MuJoCo CAD offscreen contour/seam rendering, analytical
kinematic Jacobians, coarse-to-fine robust IRLS-LM optimization, Schur-complement
observability diagnostics, and a declarative multi-stage calibration pipeline.
"""
from __future__ import annotations

__version__ = "0.2.0"

from dex_hand_eye_calib.core.active_nbv import (
    ClosedLoopConfig,
    FastFisherBank,
    run_simulated_closed_loop,
    select_next_best_poses,
)
from dex_hand_eye_calib.core.multiview import MultiViewCalibrationSolver
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    FrameBundle,
    MultiViewCalibrationResult,
    ObservabilityReport,
    PoseObservation,
    RobustKernel,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.io.mjcf_exporter import bake_joint_zeros_into_mjcf
from dex_hand_eye_calib.pipeline import (
    CalibrationPipeline,
    PipelineRunReport,
    PipelineSpec,
    QualityGateSpec,
    StageArtifact,
    StageSpec,
    create_camera,
    create_hand_driver,
    list_plugins,
    register_camera,
    register_exporter,
    register_hand_driver,
    run_exporter,
)

__all__ = [
    "__version__",
    "CalibrationMode",
    "CalibrationPipeline",
    "CalibrationResult",
    "CameraIntrinsics",
    "ClosedLoopConfig",
    "FastFisherBank",
    "FrameBundle",
    "HandEyeCalibrationSolver",
    "MultiViewCalibrationResult",
    "MultiViewCalibrationSolver",
    "ObservabilityReport",
    "PipelineRunReport",
    "PipelineSpec",
    "PoseObservation",
    "QualityGateSpec",
    "RobustKernel",
    "SE3Transform",
    "SolverConfig",
    "StageArtifact",
    "StageSpec",
    "bake_joint_zeros_into_mjcf",
    "create_camera",
    "create_hand_driver",
    "list_plugins",
    "register_camera",
    "register_exporter",
    "register_hand_driver",
    "run_exporter",
    "run_simulated_closed_loop",
    "select_next_best_poses",
]
