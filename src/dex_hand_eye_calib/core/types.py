"""Core data structures and geometric types for hand-eye & joint-zero calibration."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


class CalibrationMode(str, Enum):
    """Supported calibration optimization modes."""

    EXTRINSICS_ONLY = "extrinsics_only"  # Optimize 6-DoF T_base_camera with fixed dq_0
    ZEROS_ONLY = "zeros_only"            # Optimize N-DoF dq_0 with fixed T_base_camera
    JOINT_FULL = "joint_full"            # Jointly optimize 6-DoF T_base_camera + N-DoF dq_0


class RobustKernel(str, Enum):
    """IRLS robust M-estimator weighting kernels."""

    TRUNCATED_HUBER = "truncated_huber"
    HUBER = "huber"
    TUKEY_BIWEIGHT = "tukey_biweight"


@dataclass
class SE3Transform:
    """Rigid-body transform T_dst_src mapping p_dst = R @ p_src + t."""

    R: np.ndarray  # (3, 3) float64 orthonormal rotation matrix
    t: np.ndarray  # (3,) float64 translation in meters

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3).copy()
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3).copy()

    @classmethod
    def identity(cls) -> SE3Transform:
        return cls(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> SE3Transform:
        M = np.asarray(T, dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError(f"Expected (4, 4) SE(3) matrix, got {M.shape}")
        # Project rotation onto nearest SO(3) via SVD for numerical hygiene
        U, _, Vt = np.linalg.svd(M[:3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        return cls(R, M[:3, 3])

    @classmethod
    def from_quat_wxyz(cls, pos_m: np.ndarray, quat_wxyz: np.ndarray) -> SE3Transform:
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
        q = q / np.linalg.norm(q)
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        return cls(R, np.asarray(pos_m, dtype=np.float64))

    def as_matrix(self) -> np.ndarray:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = self.R
        M[:3, 3] = self.t
        return M

    def inverse(self) -> SE3Transform:
        R_inv = self.R.T
        t_inv = -R_inv @ self.t
        return SE3Transform(R_inv, t_inv)

    def compose(self, other: SE3Transform) -> SE3Transform:
        return SE3Transform(self.R @ other.R, self.R @ other.t + self.t)

    def quat_xyzw(self) -> np.ndarray:
        q = Rotation.from_matrix(self.R).as_quat()
        if q[3] < 0:
            q = -q
        return q.astype(np.float64)

    def quat_wxyz(self) -> np.ndarray:
        q = self.quat_xyzw()
        return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

    def euler_xyz_deg(self) -> list[float]:
        ang = Rotation.from_matrix(self.R).as_euler("xyz", degrees=True)
        return [round(float(v), 4) for v in ang]

    def delta_to(self, other: SE3Transform) -> tuple[float, float]:
        """Return (pos_delta_mm, rot_delta_deg) relative to `other`."""
        pos_mm = float(np.linalg.norm(self.t - other.t) * 1000.0)
        tr = float(np.clip((np.trace(other.R.T @ self.R) - 1.0) * 0.5, -1.0, 1.0))
        rot_deg = math.degrees(math.acos(tr))
        return pos_mm, rot_deg

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos_m": [round(float(v), 6) for v in self.t],
            "quat_wxyz": [round(float(v), 6) for v in self.quat_wxyz()],
            "quat_xyzw": [round(float(v), 6) for v in self.quat_xyzw()],
            "euler_xyz_deg": self.euler_xyz_deg(),
            "rot_matrix": [[round(float(v), 8) for v in row] for row in self.R],
            "matrix": [[round(float(v), 8) for v in row] for row in self.as_matrix()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SE3Transform:
        if "matrix" in data:
            return cls.from_matrix(np.asarray(data["matrix"], dtype=np.float64))
        if "rot_matrix" in data and "pos_m" in data:
            return cls(np.asarray(data["rot_matrix"], dtype=np.float64), np.asarray(data["pos_m"], dtype=np.float64))
        if "quat_wxyz" in data and "pos_m" in data:
            return cls.from_quat_wxyz(np.asarray(data["pos_m"]), np.asarray(data["quat_wxyz"]))
        raise ValueError(f"Cannot parse SE3Transform from keys: {list(data.keys())}")


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with optional distortion parameters."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    distortion_model: str = "plumb_bob"
    crop_xywh: tuple[int, int, int, int] | None = None

    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def dist_array(self) -> np.ndarray:
        arr = np.zeros(5, dtype=np.float64)
        n = min(5, len(self.dist_coeffs))
        arr[:n] = self.dist_coeffs[:n]
        return arr

    def is_centered_ideal(self, tol: float = 1e-4) -> bool:
        has_dist = any(abs(c) > 1e-8 for c in self.dist_coeffs)
        return (
            not has_dist
            and abs(self.fx - self.fy) < tol
            and abs(self.cx - (self.width - 1) / 2.0) < tol
            and abs(self.cy - (self.height - 1) / 2.0) < tol
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "dist_coeffs": [float(c) for c in self.dist_coeffs],
            "distortion_model": self.distortion_model,
            "crop_xywh": list(self.crop_xywh) if self.crop_xywh is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraIntrinsics:
        crop = d.get("crop_xywh")
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            dist_coeffs=tuple(float(v) for v in d.get("dist_coeffs", (0.0, 0.0, 0.0, 0.0, 0.0))),
            distortion_model=str(d.get("distortion_model", "plumb_bob")),
            crop_xywh=tuple(int(v) for v in crop) if crop is not None else None,
        )


@dataclass
class FrameBundle:
    """Unified camera observation packet (RGB / Mono / RGB-D)."""

    gray: np.ndarray                           # (H, W) uint8
    intrinsics: CameraIntrinsics
    rgb: np.ndarray | None = None              # (H, W, 3) uint8 RGB
    depth_m: np.ndarray | None = None          # (H, W) float32 meters (0 or NaN = invalid)
    optical_frame: str = "camera_optical_frame"
    timestamp_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PoseObservation:
    """Synchronized camera frame and raw hand encoder state for a single pose."""

    name: str
    frame: FrameBundle
    q_meas_raw_rad: np.ndarray                 # (N,) canonical order, raw encoder (before +dq_0)
    split: str = "train"                       # "train" | "val"
    q_cmd_cad_rad: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.q_meas_raw_rad = np.asarray(self.q_meas_raw_rad, dtype=np.float64).reshape(-1)
        if self.q_cmd_cad_rad is not None:
            self.q_cmd_cad_rad = np.asarray(self.q_cmd_cad_rad, dtype=np.float64).reshape(-1)


@dataclass
class ScheduleStage:
    """Single coarse-to-fine stage of the IRLS-LM optimization."""

    max_iters: int
    blur_sigma: float
    search_radius_px: int
    robust_k_px: float
    contour_stride: int


@dataclass
class SolverConfig:
    """Configuration for the multi-scale normal-edge IRLS-LM calibration solver."""

    schedule: tuple[ScheduleStage, ...] = (
        ScheduleStage(max_iters=4, blur_sigma=2.0, search_radius_px=14, robust_k_px=3.0, contour_stride=3),
        ScheduleStage(max_iters=5, blur_sigma=1.2, search_radius_px=8, robust_k_px=1.8, contour_stride=2),
        ScheduleStage(max_iters=6, blur_sigma=0.8, search_radius_px=5, robust_k_px=1.2, contour_stride=2),
    )
    robust_kernel: RobustKernel = RobustKernel.TRUNCATED_HUBER
    truncation_mult: float = 3.5

    # Edge extraction & matching thresholds
    min_grad: float = 6.0
    min_align_cos: float = 0.65
    prox_sigma_ratio: float = 1.25
    occluding_depth_thresh_m: float = 0.004
    palm_weight_scale: float = 1.5
    include_palm_in_zeros_only: bool = False

    # Optional RGB-D interior depth residual term (auto-used when depth_m is present & weight > 0)
    use_depth_residuals: bool = False
    depth_weight: float = 0.0
    depth_sigma_m: float = 0.003
    depth_max_residual_m: float = 0.015
    depth_stride: int = 4

    # MAP Prior precisions & LM trust-region damping
    use_extrinsics_prior: bool = False
    prior_ext_xy_std_m: float = 0.015
    prior_ext_z_std_m: float = 0.008
    prior_ext_rot_std_deg: float = 3.0
    prior_dq_std_deg: float = 10.0  # physical assembly prior (~10 deg) in correlated pixel-Fisher units
    dq_prior_center: str = "zero"   # "zero" (pull toward 0 / dq_prior_rad) | "init" (pull toward dq_0_init_rad)
    dq_prior_rad: tuple[float, ...] | None = None
    max_abs_dq_deg: float = 15.0    # physical box bound on |dq_0| preventing drift on occluded distal joints

    enable_backtracking: bool = True
    lm_init_damping: float = 1.0
    lm_trans_damping: float = 100.0
    lm_rot_damping: float = 1000.0
    lm_joint_damping: float = 25.0
    lm_scale_damping: float = 500.0
    max_step_trans_m: float = 0.008
    max_step_rot_rad: float = 0.04
    max_step_dq_deg: float = 3.5
    max_step_scale: float = 0.04

    # Observability & safety guards
    corr_length_px: float = 12.0
    min_joint_fisher_info: float = 50.0  # joints below this effective info are flagged under-observed
    freeze_under_observed_joints: bool = False

    # Initialization & evaluation options
    force_coarse_init: bool = False
    eval_blur_sigma: float = 1.0
    eval_search_radius_px: int = 8
    eval_stride: int = 2
    run_ablations: bool = True
    verbose: bool = True

    @classmethod
    def for_intrinsics(
        cls,
        fx: float,
        *,
        fast_online: bool = False,
        use_depth: bool = True,
        depth_weight: float = 0.25,
        run_ablations: bool = False,
        verbose: bool = True,
        **overrides: Any,
    ) -> SolverConfig:
        """Build a resolution-adapted IRLS-LM solver configuration scaled to focal length `fx`."""
        s = max(0.85, float(fx) / 387.0)
        if fast_online:
            schedule = (
                ScheduleStage(
                    max_iters=4,
                    blur_sigma=round(1.3 * s, 2),
                    search_radius_px=max(8, int(round(12.0 * s))),
                    robust_k_px=round(2.4 * s, 2),
                    contour_stride=max(2, int(round(2.5 * s))),
                ),
                ScheduleStage(
                    max_iters=5,
                    blur_sigma=round(0.85 * max(1.0, 0.85 * s), 2),
                    search_radius_px=max(5, int(round(6.0 * s))),
                    robust_k_px=round(1.5 * s, 2),
                    contour_stride=max(2, int(round(2.0 * s))),
                ),
            )
        else:
            schedule = (
                ScheduleStage(
                    max_iters=4,
                    blur_sigma=round(1.8 * s, 2),
                    search_radius_px=max(14, int(round(16.0 * s))),
                    robust_k_px=round(3.0 * s, 2),
                    contour_stride=max(3, int(round(3.0 * s))),
                ),
                ScheduleStage(
                    max_iters=5,
                    blur_sigma=round(1.1 * max(1.0, 0.85 * s), 2),
                    search_radius_px=max(8, int(round(9.0 * s))),
                    robust_k_px=round(1.8 * s, 2),
                    contour_stride=max(2, int(round(2.0 * s))),
                ),
                ScheduleStage(
                    max_iters=6,
                    blur_sigma=round(0.75 * max(1.0, 0.75 * s), 2),
                    search_radius_px=max(5, int(round(5.0 * s))),
                    robust_k_px=round(1.25 * s, 2),
                    contour_stride=max(2, int(round(1.5 * s))),
                ),
            )
        kw: dict[str, Any] = dict(
            schedule=schedule,
            robust_kernel=RobustKernel.TRUNCATED_HUBER,
            use_depth_residuals=bool(use_depth and depth_weight > 0.0),
            depth_weight=float(depth_weight) if use_depth else 0.0,
            depth_sigma_m=0.003,
            depth_max_residual_m=0.016,
            depth_stride=max(4, int(round(4.0 * s))),
            corr_length_px=round(12.0 * s, 1),
            eval_blur_sigma=round(0.9 * max(1.0, 0.8 * s), 2),
            eval_search_radius_px=max(8, int(round(8.0 * s))),
            eval_stride=max(2, int(round(1.6 * s))),
            run_ablations=run_ablations,
            verbose=verbose,
        )
        kw.update(overrides)
        return cls(**kw)


@dataclass
class ObservabilityReport:
    """Hessian conditioning, Schur-complement identifiability, and uncertainty metrics."""

    palm_ext_condition_number: float
    palm_ext_singular_values: list[float]
    full_ext_condition_number: float
    joint_schur_condition_number: float
    joint_effective_info: list[float]
    joint_ext_coupling_ratio: list[float]  # rho_j in [0, 1]
    dq_0_std_deg: list[float]
    ext_std_pos_mm: list[float]            # [sx, sy, sz] in camera frame
    ext_std_rot_deg: list[float]           # [srx, sry, srz] around palm pivot
    under_observed_joints: list[str]
    sigma_px_mad: float
    corr_inflation_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "palm_ext_condition_number": round(self.palm_ext_condition_number, 3),
            "palm_ext_singular_values": [round(v, 3) for v in self.palm_ext_singular_values],
            "full_ext_condition_number": round(self.full_ext_condition_number, 3),
            "joint_schur_condition_number": round(self.joint_schur_condition_number, 3),
            "joint_effective_info": [round(v, 2) for v in self.joint_effective_info],
            "joint_ext_coupling_ratio": [round(v, 4) for v in self.joint_ext_coupling_ratio],
            "dq_0_std_deg": [round(v, 3) for v in self.dq_0_std_deg],
            "ext_std_pos_mm": [round(v, 3) for v in self.ext_std_pos_mm],
            "ext_std_rot_deg": [round(v, 3) for v in self.ext_std_rot_deg],
            "under_observed_joints": list(self.under_observed_joints),
            "sigma_px_mad": round(self.sigma_px_mad, 4),
            "corr_inflation_factor": round(self.corr_inflation_factor, 3),
        }


@dataclass
class CalibrationResult:
    """Complete output of a calibration solve run."""

    mode: CalibrationMode
    T_base_camera: SE3Transform
    T_camera_base: SE3Transform
    joint_names: tuple[str, ...]
    dq_0_rad: np.ndarray
    dq_0_deg: np.ndarray
    dq_0_std_deg: np.ndarray
    dscale: np.ndarray | None
    observability: ObservabilityReport
    train_before: dict[str, Any]
    train_after: dict[str, Any]
    val_before: dict[str, Any] | None = None
    val_after: dict[str, Any] | None = None
    ablations: dict[str, Any] = field(default_factory=dict)
    repeatability: dict[str, Any] = field(default_factory=dict)
    delta_ext_pos_mm: float = 0.0
    delta_ext_rot_deg: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiViewCalibrationResult:
    """Complete output of a simultaneous M-camera (6M + N)-DoF bundle adjustment solve."""

    camera_ids: tuple[str, ...]
    per_camera_results: list[CalibrationResult]
    joint_names: tuple[str, ...]
    dq_0_rad: np.ndarray
    dq_0_deg: np.ndarray
    dq_0_std_deg: np.ndarray
    joint_schur_condition_number: float
    pairwise_transforms: dict[str, dict[str, Any]] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
