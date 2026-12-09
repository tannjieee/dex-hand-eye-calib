"""MuJoCo EGL offscreen renderer and sub-pixel contour/seam/depth sample extractor."""
from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.ndimage import find_objects

from dex_hand_eye_calib.core.pinhole import R_CV_FROM_MJ, mujoco_fovy_deg
from dex_hand_eye_calib.core.types import CameraIntrinsics, SE3Transform
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


class MuJoCoContourEngine:
    """Offscreen MuJoCo CAD renderer for segmentation, metric depth, RGB, and physical edge extraction."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        intrinsics_ideal: CameraIntrinsics,
        *,
        enable_rgb: bool = False,
        occluding_depth_thresh_m: float = 0.004,
    ) -> None:
        self.hand_spec = hand_spec
        self.intrinsics = intrinsics_ideal
        self.h = int(intrinsics_ideal.height)
        self.w = int(intrinsics_ideal.width)
        self.fx = float(intrinsics_ideal.fx)
        self.fy = float(intrinsics_ideal.fy)
        self.cx = float(intrinsics_ideal.cx)
        self.cy = float(intrinsics_ideal.cy)
        self.f_ideal = 0.5 * (self.fx + self.fy)
        self.K_ideal = intrinsics_ideal.K()
        self.occluding_depth_thresh_m = float(occluding_depth_thresh_m)

        fovy = mujoco_fovy_deg(self.h, self.f_ideal)
        self.m, self.d, self.qpos_adrs, self.dof_adrs = hand_spec.compile_mujoco(
            offwidth=self.w,
            offheight=self.h,
            camera_name="calcam",
            camera_fovy_deg=fovy,
        )
        self.cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "calcam")

        sem = hand_spec.classify_geoms(self.m)
        self.geom_label: np.ndarray = sem["geom_label"]
        self.geom_is_palm: np.ndarray = sem["geom_is_palm"]
        self.geom_finger_idx: np.ndarray = sem["geom_finger_idx"]
        self.label_is_matte: dict[int, bool] = sem["label_is_matte"]
        self.label_finger: dict[int, int] = sem["label_finger"]
        self.seam_polarity: int = sem["seam_polarity"]
        max_lbl = max([2, *self.label_is_matte.keys(), int(np.max(self.geom_label))]) + 2
        # Offset by +1 so lbl_out in [-1, max_lbl] maps directly via LUT without Python loops
        self._lbl_is_shell_lut = np.zeros(max_lbl + 2, dtype=bool)
        for l_id in range(0, max_lbl + 1):
            self._lbl_is_shell_lut[l_id + 1] = not self.label_is_matte.get(l_id, True)

        self.opt_vis = mujoco.MjvOption()
        self.opt_vis.geomgroup[:] = 0
        for g in sem["active_visual_groups"]:
            self.opt_vis.geomgroup[int(g)] = 1

        self.r_seg = mujoco.Renderer(self.m, height=self.h, width=self.w)
        self.r_seg.enable_segmentation_rendering()
        self.r_dep = mujoco.Renderer(self.m, height=self.h, width=self.w)
        self.r_dep.enable_depth_rendering()
        self.r_rgb = mujoco.Renderer(self.m, height=self.h, width=self.w) if enable_rgb else None

        self.tip_site_ids: list[int] = []
        for sname in hand_spec.tip_site_names:
            sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, sname)
            if sid >= 0:
                self.tip_site_ids.append(int(sid))

        self._k3 = np.ones((3, 3), np.uint8)
        self._k5 = np.ones((5, 5), np.uint8)

    def close(self) -> None:
        self.r_seg.close()
        self.r_dep.close()
        if self.r_rgb is not None:
            self.r_rgb.close()

    def __enter__(self) -> MuJoCoContourEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def set_camera_from_T_cb(self, R_cb: np.ndarray, t_cb: np.ndarray) -> None:
        """Set MuJoCo camera pose from OpenCV T_camera_base = (R_cb, t_cb)."""
        self.m.cam_pos[self.cam_id] = -R_cb.T @ t_cb
        self.m.cam_quat[self.cam_id] = SE3Transform(R_cb.T @ R_CV_FROM_MJ, np.zeros(3)).quat_wxyz()

    def set_qpos_canonical(self, q_cad_rad: np.ndarray) -> None:
        """Set canonical joint angles and run forward kinematics."""
        q = np.asarray(q_cad_rad, dtype=np.float64).reshape(self.hand_spec.dof)
        self.d.qpos[self.qpos_adrs] = q
        mujoco.mj_forward(self.m, self.d)

    def render_seg_depth(self, q_cad_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.set_qpos_canonical(q_cad_rad)
        self.r_seg.update_scene(self.d, camera="calcam", scene_option=self.opt_vis)
        seg = self.r_seg.render()[:, :, 0]
        self.r_dep.update_scene(self.d, camera="calcam", scene_option=self.opt_vis)
        dep = self.r_dep.render()
        return seg, dep

    def render_rgb(self, q_cad_rad: np.ndarray) -> np.ndarray | None:
        if self.r_rgb is None:
            return None
        self.set_qpos_canonical(q_cad_rad)
        self.r_rgb.update_scene(self.d, camera="calcam", scene_option=self.opt_vis)
        return self.r_rgb.render()

    def extract_contour_samples(
        self,
        seg: np.ndarray,
        depth: np.ndarray,
        *,
        stride: int = 2,
        include_palm: bool = True,
        palm_weight_scale: float = 1.5,
    ) -> dict[str, np.ndarray]:
        """Extract 0.5-px bias-corrected oriented contours & directed material seams."""
        h, w = self.h, self.w
        lbl = np.full(seg.shape, -1, dtype=np.int32)
        valid = (seg >= 0) & (seg < self.m.ngeom)
        lbl[valid] = self.geom_label[seg[valid]]

        excl_dil = cv2.dilate((lbl == 0).astype(np.uint8), self._k5) > 0
        occ_dz = self.occluding_depth_thresh_m
        lbl_nonneg = np.maximum(lbl, 0)
        slices = find_objects(lbl_nonneg)

        pts_u, pts_v, pts_nx, pts_ny, pts_z, pts_gid, pts_w, pts_pol = [], [], [], [], [], [], [], []
        for ul_minus_1, slc in enumerate(slices):
            if slc is None:
                continue
            ul_int = ul_minus_1 + 1
            if not include_palm and ul_int in (1, 2):
                continue
            sy, sx = slc
            ry0, ry1 = max(0, sy.start - 2), min(h, sy.stop + 2)
            rx0, rx1 = max(0, sx.start - 2), min(w, sx.stop + 2)
            mask_roi = (lbl[ry0:ry1, rx0:rx1] == ul_int).astype(np.uint8)
            bdy_roi = (mask_roi - cv2.erode(mask_roi, self._k3)) > 0
            bdy_roi &= ~excl_dil[ry0:ry1, rx0:rx1]
            rys, rxs = np.where(bdy_roi)
            if rys.size < 8:
                continue
            ys = rys + ry0
            xs = rxs + rx0
            if stride > 1:
                ys = ys[::stride]
                xs = xs[::stride]

            y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
            x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)
            sub = cv2.GaussianBlur((lbl[y0:y1, x0:x1] == ul_int).astype(np.float32), (5, 5), 1.0)
            mx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
            my = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
            nx = -mx[ys - y0, xs - x0]
            ny = -my[ys - y0, xs - x0]
            nrm = np.hypot(nx, ny)
            ok = nrm > 1e-3
            ys, xs, nx, ny = ys[ok], xs[ok], nx[ok] / nrm[ok], ny[ok] / nrm[ok]

            xo = np.clip(np.rint(xs + 2.0 * nx).astype(np.int32), 0, w - 1)
            yo = np.clip(np.rint(ys + 2.0 * ny).astype(np.int32), 0, h - 1)
            z_in = depth[ys, xs]
            z_out = depth[yo, xo]
            lbl_out = lbl[yo, xo]

            is_bg = lbl_out == -1
            is_occluding = (~is_bg) & (lbl_out != 0) & (z_in < z_out - occ_dz)
            is_flush = (~is_bg) & (lbl_out != 0) & (np.abs(z_in - z_out) <= occ_dz)

            if ul_int == 1:  # palm matte pad
                is_seam = is_flush & (lbl_out == 2)
                keep = is_bg | is_occluding | is_seam
                pol = np.where(is_seam, self.seam_polarity, 0).astype(np.int8)
                wt = np.where(is_seam, 2.2, 1.5) * palm_weight_scale
            elif ul_int == 2:  # palm shell
                keep = is_bg | is_occluding
                pol = np.zeros(ys.size, dtype=np.int8)
                wt = np.where(is_bg, 1.2, 0.5) * palm_weight_scale
            else:
                is_matte = self.label_is_matte.get(ul_int, False)
                if is_matte:
                    out_is_shell = self._lbl_is_shell_lut[lbl_out + 1]
                    is_seam = is_flush & out_is_shell
                    keep = is_bg | is_occluding | is_seam
                    pol = np.where(is_seam, self.seam_polarity, 0).astype(np.int8)
                    wt = np.where(is_bg, 1.3, np.where(is_occluding, 1.0, 0.9))
                else:
                    keep = is_bg | is_occluding
                    pol = np.zeros(ys.size, dtype=np.int8)
                    wt = np.where(is_bg, 1.1, 0.8)

            if not np.any(keep):
                continue
            ys, xs, nx, ny = ys[keep], xs[keep], nx[keep], ny[keep]
            # 0.5-pixel outward shift removes morphological erosion shrinkage bias
            pts_u.append(xs.astype(np.float64) + 0.5 * nx)
            pts_v.append(ys.astype(np.float64) + 0.5 * ny)
            pts_nx.append(nx.astype(np.float64))
            pts_ny.append(ny.astype(np.float64))
            pts_z.append(z_in[keep].astype(np.float64))
            pts_gid.append(seg[ys, xs].astype(np.int32))
            pts_w.append(wt[keep].astype(np.float64))
            pts_pol.append(pol[keep].astype(np.int8))

        if not pts_u:
            empty_f = np.zeros(0, dtype=np.float64)
            return {
                "u": empty_f, "v": empty_f, "nx": empty_f, "ny": empty_f, "z": empty_f,
                "gid": np.zeros(0, dtype=np.int32), "w": empty_f, "pol": np.zeros(0, dtype=np.int8),
            }
        return {
            "u": np.concatenate(pts_u),
            "v": np.concatenate(pts_v),
            "nx": np.concatenate(pts_nx),
            "ny": np.concatenate(pts_ny),
            "z": np.concatenate(pts_z),
            "gid": np.concatenate(pts_gid),
            "w": np.concatenate(pts_w),
            "pol": np.concatenate(pts_pol),
        }

    def extract_depth_interior_samples(
        self,
        seg: np.ndarray,
        cad_depth_m: np.ndarray,
        obs_depth_m: np.ndarray,
        *,
        stride: int = 4,
        max_residual_m: float = 0.015,
        include_palm: bool = True,
    ) -> dict[str, np.ndarray]:
        """Extract eroded interior surface samples with valid RGB-D depth observations."""
        lbl = np.full(seg.shape, -1, dtype=np.int32)
        valid_seg = (seg >= 0) & (seg < self.m.ngeom)
        lbl[valid_seg] = self.geom_label[seg[valid_seg]]

        fg = lbl > 0 if include_palm else (lbl >= 10)
        # Erode inward by 5px to avoid depth-discontinuity flying pixels at silhouettes
        interior = cv2.erode(fg.astype(np.uint8), self._k5) > 0
        obs_ok = np.isfinite(obs_depth_m) & (obs_depth_m > 0.04) & (obs_depth_m < 2.0)
        cad_ok = np.isfinite(cad_depth_m) & (cad_depth_m > 0.04) & (cad_depth_m < 2.0)
        mask = interior & obs_ok & cad_ok
        ys, xs = np.where(mask)
        if ys.size == 0:
            empty_f = np.zeros(0, dtype=np.float64)
            return {"u": empty_f, "v": empty_f, "z": empty_f, "res_m": empty_f, "gid": np.zeros(0, dtype=np.int32)}

        if stride > 1:
            keep_grid = ((ys % stride) == 0) & ((xs % stride) == 0)
            ys, xs = ys[keep_grid], xs[keep_grid]

        z_cad = cad_depth_m[ys, xs].astype(np.float64)
        z_obs = obs_depth_m[ys, xs].astype(np.float64)
        res_m = z_obs - z_cad
        inlier = np.abs(res_m) <= float(max_residual_m)
        ys, xs, z_cad, res_m = ys[inlier], xs[inlier], z_cad[inlier], res_m[inlier]
        return {
            "u": xs.astype(np.float64),
            "v": ys.astype(np.float64),
            "z": z_cad,
            "res_m": res_m,
            "gid": seg[ys, xs].astype(np.int32),
        }
