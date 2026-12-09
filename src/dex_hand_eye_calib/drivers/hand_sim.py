"""Synthetic MuJoCo camera + hand calibration testbench with known ground truth (T_bc, dq_0)."""
from __future__ import annotations

import cv2
import numpy as np

from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle, PoseObservation, SE3Transform
from dex_hand_eye_calib.models.hand_spec import HandModelSpec
from dex_hand_eye_calib.models.pose_planner import CalibrationPose


class SimulatedCalibrationRig:
    """Renders realistic synthetic hand images + noisy depth from known ground truth (T_bc_gt, dq_0_gt)."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        intrinsics: CameraIntrinsics,
        T_base_camera_gt: SE3Transform,
        dq_0_gt_rad: np.ndarray,
        *,
        image_noise_std: float = 1.5,
        depth_noise_m: float = 0.001,
        bg_intensity: int = 28,
        seed: int = 42,
    ) -> None:
        self.hand_spec = hand_spec
        self.intrinsics = intrinsics
        self.T_bc_gt = T_base_camera_gt
        self.dq_0_gt_rad = np.asarray(dq_0_gt_rad, dtype=np.float64).reshape(hand_spec.dof)
        self.image_noise_std = float(image_noise_std)
        self.depth_noise_m = float(depth_noise_m)
        self.bg_intensity = int(bg_intensity)
        self.rng = np.random.default_rng(seed)

    def generate_dataset(self, poses: list[CalibrationPose], *, include_depth: bool = True) -> list[PoseObservation]:
        """Generate synthetic observations where physical hand is at q_true = q_meas_raw + dq_0_gt."""
        obs_list: list[PoseObservation] = []
        T_cb_gt = self.T_bc_gt.inverse()

        with MuJoCoContourEngine(self.hand_spec, self.intrinsics, enable_rgb=True) as eng:
            eng.set_camera_from_T_cb(T_cb_gt.R, T_cb_gt.t)
            for p in poses:
                # Suppose encoder reads q_meas_raw = p.q_cad_rad - dq_0_gt so physical CAD is at p.q_cad_rad
                q_true = p.q_cad_rad.copy()
                q_meas_raw = q_true - self.dq_0_gt_rad

                seg, dep = eng.render_seg_depth(q_true)
                rgb_cad = eng.render_rgb(q_true)
                assert rgb_cad is not None

                # Synthesize realistic high-contrast grayscale & RGB with distinct matte pad vs bright metal
                lbl = np.full(seg.shape, -1, dtype=np.int32)
                valid = (seg >= 0) & (seg < eng.m.ngeom)
                lbl[valid] = eng.geom_label[seg[valid]]

                rgb = rgb_cad.copy()
                bg_mask = lbl < 0
                rgb[bg_mask] = self.bg_intensity

                # Enhance matte-dark vs bright-metal contrast (mimicking real anodized aluminum + matte silicone)
                matte_mask = np.zeros(seg.shape, dtype=bool)
                shell_mask = np.zeros(seg.shape, dtype=bool)
                for ul, is_m in eng.label_is_matte.items():
                    if is_m:
                        matte_mask |= lbl == ul
                    else:
                        shell_mask |= lbl == ul
                rgb[matte_mask] = np.clip(rgb[matte_mask].astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
                rgb[shell_mask] = np.clip(rgb[shell_mask].astype(np.float32) * 1.15 + 22.0, 0, 255).astype(np.uint8)

                if self.image_noise_std > 0:
                    noise = self.rng.normal(0.0, self.image_noise_std, size=rgb.shape)
                    rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

                depth_obs = None
                if include_depth:
                    depth_obs = np.where(lbl > 0, dep.astype(np.float32), 0.0)
                    if self.depth_noise_m > 0:
                        d_noise = self.rng.normal(0.0, self.depth_noise_m, size=depth_obs.shape).astype(np.float32)
                        depth_obs = np.where(depth_obs > 0.0, np.maximum(0.05, depth_obs + d_noise), 0.0)

                frame = FrameBundle(
                    gray=gray,
                    rgb=rgb,
                    depth_m=depth_obs,
                    intrinsics=self.intrinsics,
                    optical_frame="sim_optical_frame",
                    meta={"synthetic": True},
                )
                obs_list.append(
                    PoseObservation(
                        name=p.name,
                        split=p.split,
                        frame=frame,
                        q_meas_raw_rad=q_meas_raw,
                        q_cmd_cad_rad=p.q_cad_rad,
                    )
                )
        return obs_list
