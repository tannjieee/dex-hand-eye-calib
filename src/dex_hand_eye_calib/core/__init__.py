"""Core mathematical and algorithmic layer (zero hardware SDK dependencies)."""
from dex_hand_eye_calib.core.active_nbv import (
    ClosedLoopConfig,
    FastFisherBank,
    build_default_seed_and_val_poses,
    build_safe_candidate_pool,
    order_poses_min_travel,
    render_convergence_plot,
    run_simulated_closed_loop,
    select_next_best_poses,
)
from dex_hand_eye_calib.core.intrinsics import (
    ChessboardSample,
    IntrinsicCalibrationReport,
    calibrate_intrinsics_from_directory,
    calibrate_intrinsics_from_samples,
    detect_chessboard_subpixel,
)
from dex_hand_eye_calib.core.jacobians import (
    compute_depth_jacobian,
    compute_normal_jacobian,
    compute_numerical_normal_jacobian,
)
from dex_hand_eye_calib.core.matching import find_normal_residuals, precompute_multiscale_gradients
from dex_hand_eye_calib.core.multiview import MultiViewCalibrationSolver, compute_pairwise_camera_transforms
from dex_hand_eye_calib.core.observability import analyze_multiview_observability, analyze_observability
from dex_hand_eye_calib.core.pinhole import (
    R_CV_FROM_MJ,
    IdealPinholeRectifier,
    apply_manual_delta_to_T_bc,
    look_at_T_cb,
    make_ideal_pinhole_intrinsics,
    perturb_T_cb_around_pivot,
)
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver, downsample_observations_2x
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    FrameBundle,
    MultiViewCalibrationResult,
    ObservabilityReport,
    PoseObservation,
    RobustKernel,
    ScheduleStage,
    SE3Transform,
    SolverConfig,
)

__all__ = [
    "R_CV_FROM_MJ",
    "CalibrationMode",
    "CalibrationResult",
    "CameraIntrinsics",
    "ChessboardSample",
    "ClosedLoopConfig",
    "FastFisherBank",
    "FrameBundle",
    "HandEyeCalibrationSolver",
    "IdealPinholeRectifier",
    "IntrinsicCalibrationReport",
    "MuJoCoContourEngine",
    "MultiViewCalibrationResult",
    "MultiViewCalibrationSolver",
    "ObservabilityReport",
    "PoseObservation",
    "RobustKernel",
    "SE3Transform",
    "ScheduleStage",
    "SolverConfig",
    "analyze_multiview_observability",
    "analyze_observability",
    "apply_manual_delta_to_T_bc",
    "build_default_seed_and_val_poses",
    "build_safe_candidate_pool",
    "calibrate_intrinsics_from_directory",
    "calibrate_intrinsics_from_samples",
    "compute_depth_jacobian",
    "compute_normal_jacobian",
    "compute_numerical_normal_jacobian",
    "compute_pairwise_camera_transforms",
    "detect_chessboard_subpixel",
    "downsample_observations_2x",
    "find_normal_residuals",
    "look_at_T_cb",
    "make_ideal_pinhole_intrinsics",
    "order_poses_min_travel",
    "perturb_T_cb_around_pivot",
    "precompute_multiscale_gradients",
    "render_convergence_plot",
    "run_simulated_closed_loop",
    "select_next_best_poses",
]
