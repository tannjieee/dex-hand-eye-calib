"""Ideal centered pinhole rectification and SE(3) pivot-decoupled transforms."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle, SE3Transform

# MuJoCo camera (-Z forward, +Y up, +X right) <-> OpenCV optical (+Z forward, +Y down, +X right)
R_CV_FROM_MJ = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


def make_ideal_pinhole_intrinsics(intr: CameraIntrinsics) -> tuple[CameraIntrinsics, float]:
    """Create a centered, zero-distortion, square-pixel pinhole matching MuJoCo's camera."""
    f_ideal = 0.5 * float(intr.fx + intr.fy)
    ideal = CameraIntrinsics(
        width=intr.width,
        height=intr.height,
        fx=f_ideal,
        fy=f_ideal,
        cx=(intr.width - 1) / 2.0,
        cy=(intr.height - 1) / 2.0,
        dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        distortion_model="none",
        crop_xywh=intr.crop_xywh,
    )
    return ideal, f_ideal


class IdealPinholeRectifier:
    """Zero-3D-rotation undistortion & principal-point centering remap for MuJoCo alignment."""

    def __init__(self, src_intrinsics: CameraIntrinsics) -> None:
        self.src = src_intrinsics
        self.ideal, self.f_ideal = make_ideal_pinhole_intrinsics(src_intrinsics)
        self.K_src = src_intrinsics.K()
        self.K_ideal = self.ideal.K()
        self._is_identity = src_intrinsics.is_centered_ideal()
        if not self._is_identity:
            dist = src_intrinsics.dist_array()
            if src_intrinsics.distortion_model.endswith("inverse_brown_conrady"):
                # Depth grid on D405 has zero distortion; color already rectified to depth grid.
                # If non-zero inverse Brown-Conrady coeffs are ever passed directly, approximate inverse cleanly.
                if np.max(np.abs(dist)) > 1e-8:
                    self._map1, self._map2 = self._build_inverse_brown_maps(src_intrinsics, self.ideal)
                else:
                    self._map1, self._map2 = cv2.initUndistortRectifyMap(
                        self.K_src, np.zeros(5), None, self.K_ideal,
                        (src_intrinsics.width, src_intrinsics.height), cv2.CV_32FC1,
                    )
            else:
                self._map1, self._map2 = cv2.initUndistortRectifyMap(
                    self.K_src, dist, None, self.K_ideal,
                    (src_intrinsics.width, src_intrinsics.height), cv2.CV_32FC1,
                )
        else:
            self._map1 = self._map2 = None

    @staticmethod
    def _build_inverse_brown_maps(
        src: CameraIntrinsics, ideal: CameraIntrinsics
    ) -> tuple[np.ndarray, np.ndarray]:
        u, v = np.meshgrid(
            np.arange(ideal.width, dtype=np.float64),
            np.arange(ideal.height, dtype=np.float64),
        )
        x = (u - ideal.cx) / ideal.fx
        y = (v - ideal.cy) / ideal.fy
        k1, k2, p1, p2, k3 = src.dist_array()
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
        map_x = (xd * src.fx + src.cx).astype(np.float32)
        map_y = (yd * src.fy + src.cy).astype(np.float32)
        return map_x, map_y

    def rectify_image(self, img: np.ndarray, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
        if self._is_identity:
            return img.copy()
        assert self._map1 is not None and self._map2 is not None
        return cv2.remap(img, self._map1, self._map2, interp)

    def rectify_depth(self, depth_m: np.ndarray) -> np.ndarray:
        if self._is_identity:
            return depth_m.copy()
        assert self._map1 is not None and self._map2 is not None
        return cv2.remap(depth_m, self._map1, self._map2, cv2.INTER_NEAREST, borderValue=0.0)

    def rectify_frame(self, frame: FrameBundle) -> FrameBundle:
        gray_id = self.rectify_image(frame.gray, cv2.INTER_LINEAR)
        rgb_id = self.rectify_image(frame.rgb, cv2.INTER_LINEAR) if frame.rgb is not None else None
        dep_id = self.rectify_depth(frame.depth_m) if frame.depth_m is not None else None
        return FrameBundle(
            gray=gray_id,
            rgb=rgb_id,
            depth_m=dep_id,
            intrinsics=self.ideal,
            optical_frame=frame.optical_frame,
            timestamp_s=frame.timestamp_s,
            meta={**frame.meta, "rectified_to_ideal_pinhole": True},
        )


def mujoco_fovy_deg(height: int, f_ideal: float) -> float:
    return math.degrees(2.0 * math.atan((height / 2.0) / float(f_ideal)))


def look_at_T_cb(
    eye_base: np.ndarray,
    target_base: np.ndarray,
    up_hint_base: np.ndarray,
) -> SE3Transform:
    """Build OpenCV T_camera_base from camera eye/target/up expressed in hand base frame."""
    eye = np.asarray(eye_base, dtype=np.float64)
    target = np.asarray(target_base, dtype=np.float64)
    up_hint = np.asarray(up_hint_base, dtype=np.float64)

    z_mj = eye - target
    z_mj /= np.linalg.norm(z_mj)
    x_mj = np.cross(up_hint, z_mj)
    x_norm = np.linalg.norm(x_mj)
    if x_norm < 1e-8:
        alt = np.array([1.0, 0.0, 0.0]) if abs(z_mj[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_mj = np.cross(alt, z_mj)
        x_norm = np.linalg.norm(x_mj)
    x_mj /= x_norm
    y_mj = np.cross(z_mj, x_mj)
    R_bmj = np.column_stack([x_mj, y_mj, z_mj])
    R_bc = R_bmj @ R_CV_FROM_MJ
    R_cb = R_bc.T
    t_cb = -R_cb @ eye
    return SE3Transform(R_cb, t_cb)


def perturb_T_cb_around_pivot(
    R_cb: np.ndarray,
    t_cb: np.ndarray,
    dx6: np.ndarray,
    pivot_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decoupled 6-DoF update: rotate hand around `pivot_base` + translate in camera frame.

    dx6 = [dtx_c, dty_c, dtz_c, drx_b, dry_b, drz_b]
    """
    dtx, dty, dtz, drx, dry, drz = [float(v) for v in dx6]
    dR = Rotation.from_rotvec([drx, dry, drz]).as_matrix()
    piv = np.asarray(pivot_base, dtype=np.float64)
    R_new = R_cb @ dR
    t_new = t_cb + R_cb @ (piv - dR @ piv) + np.array([dtx, dty, dtz], dtype=np.float64)
    return R_new, t_new


def apply_manual_delta_to_T_bc(
    T_bc_base: SE3Transform,
    *,
    pivot_base: np.ndarray,
    delta_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    delta_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    frame: str = "hand",
) -> SE3Transform:
    """Apply intuitive 6-DoF fine-tuning offset around `pivot_base` to T_base_camera."""
    T_cb = T_bc_base.inverse()
    R0, t0 = T_cb.R, T_cb.t
    piv = np.asarray(pivot_base, dtype=np.float64)
    dt = np.asarray(delta_mm, dtype=np.float64) * 1e-3
    dR_local = Rotation.from_euler("xyz", delta_rpy_deg, degrees=True).as_matrix()

    if frame == "camera":
        p_piv_c = R0 @ piv + t0
        R1 = dR_local @ R0
        t1 = p_piv_c - dR_local @ (p_piv_c - t0) + dt
    else:
        R1 = R0 @ dR_local
        t1 = t0 + R0 @ (piv - dR_local @ piv + dt)

    return SE3Transform(R1, t1).inverse()
