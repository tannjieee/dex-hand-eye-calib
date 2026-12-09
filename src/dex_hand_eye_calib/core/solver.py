"""Unified SE(3) x R^N multi-scale IRLS-LM calibration solver for hand-eye & joint zeros."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dex_hand_eye_calib.core.coarse_init import (
    coarse_global_init_from_motion,
    coarse_global_init_static_palm,
)
from dex_hand_eye_calib.core.jacobians import compute_depth_jacobian, compute_normal_jacobian
from dex_hand_eye_calib.core.matching import find_normal_residuals, precompute_multiscale_gradients
from dex_hand_eye_calib.core.observability import analyze_observability
from dex_hand_eye_calib.core.pinhole import IdealPinholeRectifier, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    FrameBundle,
    PoseObservation,
    RobustKernel,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def _irls_weights(abs_res: np.ndarray, k: float, kernel: RobustKernel, trunc_mult: float) -> np.ndarray:
    """Compute robust M-estimator weights w(r) = psi(r) / r for IRLS."""
    k_eff = max(float(k), 1e-6)
    if kernel == RobustKernel.HUBER:
        return np.where(abs_res <= k_eff, 1.0, k_eff / np.maximum(abs_res, 1e-6))
    if kernel == RobustKernel.TUKEY_BIWEIGHT:
        c = k_eff * trunc_mult
        u = abs_res / max(c, 1e-6)
        return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    # Default: TRUNCATED_HUBER
    w = np.where(abs_res <= k_eff, 1.0, k_eff / np.maximum(abs_res, 1e-6))
    return np.where(abs_res > trunc_mult * k_eff, 0.0, w)


def _robust_energy(abs_res: np.ndarray, k: float, kernel: RobustKernel, trunc_mult: float) -> np.ndarray:
    """Exact continuous M-estimator potential rho(r) matching `d(rho)/dr = r * _irls_weights(r)`."""
    k_eff = max(float(k), 1e-6)
    if kernel == RobustKernel.HUBER:
        return np.where(abs_res <= k_eff, 0.5 * abs_res * abs_res, k_eff * (abs_res - 0.5 * k_eff))
    if kernel == RobustKernel.TUKEY_BIWEIGHT:
        c = max(k_eff * trunc_mult, 1e-6)
        u2 = np.minimum((abs_res / c) ** 2, 1.0)
        return (c * c / 6.0) * (1.0 - (1.0 - u2) ** 3)
    # Default: TRUNCATED_HUBER (continuous flat top at c = trunc_mult * k_eff)
    c = max(trunc_mult * k_eff, k_eff)
    quad_hub = np.where(abs_res <= k_eff, 0.5 * abs_res * abs_res, k_eff * (abs_res - 0.5 * k_eff))
    cap = k_eff * (c - 0.5 * k_eff)
    return np.where(abs_res > c, cap, quad_hub)


def downsample_observations_2x(observations: list[PoseObservation]) -> list[PoseObservation]:
    """Exact 2x area-decimated observation pyramid for sub-2s online closed-loop rounds on HD streams."""
    if not observations:
        return []
    intr0 = observations[0].frame.intrinsics
    if intr0.width < 960 or (intr0.width % 2) != 0 or (intr0.height % 2) != 0:
        return list(observations)
    out: list[PoseObservation] = []
    for obs in observations:
        fr = obs.frame
        intr = fr.intrinsics
        hw, hh = intr.width // 2, intr.height // 2
        intr_ds = CameraIntrinsics(
            width=hw,
            height=hh,
            fx=0.5 * intr.fx,
            fy=0.5 * intr.fy,
            cx=0.5 * (intr.cx - 0.5),
            cy=0.5 * (intr.cy - 0.5),
            dist_coeffs=intr.dist_coeffs,
            distortion_model=intr.distortion_model,
            crop_xywh=None,
        )
        gray_ds = cv2.resize(fr.gray, (hw, hh), interpolation=cv2.INTER_AREA)
        rgb_ds = cv2.resize(fr.rgb, (hw, hh), interpolation=cv2.INTER_AREA) if fr.rgb is not None else None
        dep_ds: np.ndarray | None = None
        if fr.depth_m is not None:
            blk = fr.depth_m.reshape(hh, 2, hw, 2)
            val = np.isfinite(blk) & (blk > 0.0)
            cnt = np.sum(val, axis=(1, 3))
            s_d = np.sum(np.where(val, blk, 0.0), axis=(1, 3))
            dep_ds = np.where(cnt >= 2, s_d / np.maximum(cnt, 1), 0.0).astype(np.float32)
        out.append(
            PoseObservation(
                name=obs.name,
                split=obs.split,
                frame=FrameBundle(
                    gray=gray_ds,
                    rgb=rgb_ds,
                    depth_m=dep_ds,
                    intrinsics=intr_ds,
                    optical_frame=fr.optical_frame,
                    timestamp_s=fr.timestamp_s,
                    meta=dict(fr.meta),
                ),
                q_meas_raw_rad=obs.q_meas_raw_rad.copy(),
                q_cmd_cad_rad=None if obs.q_cmd_cad_rad is None else obs.q_cmd_cad_rad.copy(),
                meta=dict(obs.meta),
            )
        )
    return out


class HandEyeCalibrationSolver:
    """Model-agnostic SE(3) camera extrinsics + N-DoF joint zero-offset calibration engine."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        intrinsics: CameraIntrinsics,
        *,
        enable_rgb: bool = False,
        occluding_depth_thresh_m: float = 0.004,
    ) -> None:
        self.hand_spec = hand_spec
        self.rectifier = IdealPinholeRectifier(intrinsics)
        self.intrinsics_ideal = self.rectifier.ideal
        self.engine = MuJoCoContourEngine(
            hand_spec,
            self.intrinsics_ideal,
            enable_rgb=enable_rgb,
            occluding_depth_thresh_m=occluding_depth_thresh_m,
        )

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> HandEyeCalibrationSolver:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def rectify_observations(self, observations: list[PoseObservation]) -> list[PoseObservation]:
        """Ensure every observation frame is rectified onto the centered ideal pinhole grid."""
        out: list[PoseObservation] = []
        for obs in observations:
            frame = obs.frame
            if not frame.intrinsics.is_centered_ideal():
                rect = self.rectifier if frame.intrinsics == self.rectifier.src else IdealPinholeRectifier(frame.intrinsics)
                frame = rect.rectify_frame(frame)
            out.append(
                PoseObservation(
                    name=obs.name,
                    frame=frame,
                    q_meas_raw_rad=obs.q_meas_raw_rad.copy(),
                    split=obs.split,
                    q_cmd_cad_rad=None if obs.q_cmd_cad_rad is None else obs.q_cmd_cad_rad.copy(),
                    meta=dict(obs.meta),
                )
            )
        return out

    def evaluate(
        self,
        observations: list[PoseObservation],
        T_base_camera: SE3Transform,
        dq_0_rad: np.ndarray,
        *,
        dscale: np.ndarray | None = None,
        blur_sigma: float = 1.0,
        search_radius_px: int = 8,
        min_grad: float = 6.0,
        stride: int = 2,
    ) -> dict[str, Any]:
        """Evaluate fixed-scale normal-edge residuals overall, per finger group, and per pose."""
        if not observations:
            return {}
        rect_obs = self.rectify_observations(observations)
        grays = [o.frame.gray for o in rect_obs]
        grads = precompute_multiscale_gradients(grays, (blur_sigma,))
        gxs, gys = grads[float(blur_sigma)]

        T_cb = T_base_camera.inverse()
        self.engine.set_camera_from_T_cb(T_cb.R, T_cb.t)

        dof = self.hand_spec.dof
        scale = np.ones(dof, dtype=np.float64) if dscale is None else (1.0 + np.asarray(dscale, dtype=np.float64))
        dq = np.asarray(dq_0_rad, dtype=np.float64).reshape(dof)

        n_groups = len(self.hand_spec.finger_groups)
        palm_res: list[np.ndarray] = []
        fing_res: list[np.ndarray] = []
        depth_res_mm: list[np.ndarray] = []
        rad_all: list[np.ndarray] = []
        rad_bias_all: list[np.ndarray] = []
        rad_abs_all: list[np.ndarray] = []
        per_group: dict[int, list[np.ndarray]] = {i: [] for i in range(n_groups)}
        per_pose: list[dict[str, Any]] = []

        for k, obs in enumerate(rect_obs):
            q_eff = scale * obs.q_meas_raw_rad + dq
            seg, dep = self.engine.render_seg_depth(q_eff)
            samples = self.engine.extract_contour_samples(seg, dep, stride=stride, include_palm=True)
            res, valid, _ = find_normal_residuals(
                samples, gxs[k], gys[k], search_radius=search_radius_px, min_grad=min_grad
            )
            r_v = res[valid]
            ar = np.abs(r_v)
            gids = samples["gid"][valid]
            is_p = self.engine.geom_is_palm[gids]
            fidx = self.engine.geom_finger_idx[gids]

            # Track normalized image-plane radial distortion bias
            if r_v.size:
                rx = (samples["u"][valid] - self.engine.cx) / self.engine.fx
                ry = (samples["v"][valid] - self.engine.cy) / self.engine.fy
                rr = np.hypot(rx, ry)
                n_dot_r = samples["nx"][valid] * (rx / np.maximum(rr, 1e-6)) + samples["ny"][valid] * (ry / np.maximum(rr, 1e-6))
                m_rad = np.abs(n_dot_r) > 0.5
                if m_rad.any():
                    rad_all.append(rr[m_rad])
                    rad_bias_all.append(r_v[m_rad] * np.sign(n_dot_r[m_rad]))
                    rad_abs_all.append(ar[m_rad])

            rp = ar[is_p]
            rf = ar[~is_p]
            if rp.size:
                palm_res.append(rp)
            if rf.size:
                fing_res.append(rf)
            for gi in range(n_groups):
                m_gi = fidx == gi
                if m_gi.any():
                    per_group[gi].append(ar[m_gi])

            pose_entry: dict[str, Any] = {
                "name": obs.name,
                "split": obs.split,
                "palm_med_px": round(float(np.median(rp)), 3) if rp.size else -1.0,
                "fing_med_px": round(float(np.median(rf)), 3) if rf.size else -1.0,
                "fing_mean_px": round(float(rf.mean()), 3) if rf.size else -1.0,
                "fing_p90_px": round(float(np.percentile(rf, 90)), 3) if rf.size else -1.0,
                "n_fing": int(rf.size),
            }

            if obs.frame.depth_m is not None:
                dsamp = self.engine.extract_depth_interior_samples(
                    seg, dep, obs.frame.depth_m, stride=4, max_residual_m=0.025
                )
                if dsamp["res_m"].size:
                    dr_mm = np.abs(dsamp["res_m"]) * 1000.0
                    depth_res_mm.append(dr_mm)
                    pose_entry["depth_med_mm"] = round(float(np.median(dr_mm)), 3)

            per_pose.append(pose_entry)

        all_p = np.concatenate(palm_res) if palm_res else np.array([0.0])
        all_f = np.concatenate(fing_res) if fing_res else np.array([0.0])
        group_summary: dict[str, Any] = {}
        for gi, gname in enumerate(self.hand_spec.finger_group_names):
            arr = np.concatenate(per_group[gi]) if per_group[gi] else np.array([0.0])
            group_summary[gname] = {
                "med_px": round(float(np.median(arr)), 3),
                "mean_px": round(float(arr.mean()), 3),
                "p90_px": round(float(np.percentile(arr, 90)), 3),
                "n": int(arr.size),
            }

        summary: dict[str, Any] = {
            "palm_med_px": round(float(np.median(all_p)), 3),
            "palm_mean_px": round(float(all_p.mean()), 3),
            "fing_med_px": round(float(np.median(all_f)), 3),
            "fing_mean_px": round(float(all_f.mean()), 3),
            "fing_p90_px": round(float(np.percentile(all_f, 90)), 3),
            "n_palm": int(all_p.size) if palm_res else 0,
            "n_fing": int(all_f.size) if fing_res else 0,
            "per_finger": group_summary,
            "per_pose": per_pose,
        }
        if depth_res_mm:
            all_d = np.concatenate(depth_res_mm)
            summary["depth_med_mm"] = round(float(np.median(all_d)), 3)
            summary["depth_mean_mm"] = round(float(all_d.mean()), 3)
            summary["n_depth"] = int(all_d.size)
        if rad_all:
            rr_cat = np.concatenate(rad_all)
            rb_cat = np.concatenate(rad_bias_all)
            ra_cat = np.concatenate(rad_abs_all)
            bins: dict[str, Any] = {}
            for lo, hi in ((0.0, 0.25), (0.25, 0.45), (0.45, 0.75)):
                m = (rr_cat >= lo) & (rr_cat < hi)
                if int(m.sum()) >= 15:
                    bins[f"r_{lo:.2f}_{hi:.2f}"] = {
                        "n": int(m.sum()),
                        "abs_med_px": round(float(np.median(ra_cat[m])), 3),
                        "signed_radial_bias_px": round(float(np.median(rb_cat[m])), 3),
                    }
            summary["radial_distortion_bins"] = bins
        return summary

    def _run_irls_core(
        self,
        train_obs: list[PoseObservation],
        T_bc_init: SE3Transform,
        dq_init_rad: np.ndarray,
        *,
        mode: CalibrationMode,
        config: SolverConfig,
        include_scale: bool = False,
    ) -> dict[str, Any]:
        dof = self.hand_spec.dof
        opt_ext = mode in (CalibrationMode.EXTRINSICS_ONLY, CalibrationMode.JOINT_FULL)
        opt_dq = mode in (CalibrationMode.ZEROS_ONLY, CalibrationMode.JOINT_FULL)
        opt_scale = opt_dq and include_scale

        ncols = 6 + dof + (dof if opt_scale else 0)
        grays = [o.frame.gray for o in train_obs]
        q_list = [o.q_meas_raw_rad for o in train_obs]
        depths = [o.frame.depth_m for o in train_obs]
        n_poses = len(train_obs)

        sigmas = tuple(st.blur_sigma for st in config.schedule)
        grad_scales = precompute_multiscale_gradients(grays, sigmas)

        T_cb_init = T_bc_init.inverse()
        R_init, t_init = T_cb_init.R.copy(), T_cb_init.t.copy()
        R_cur, t_cur = R_init.copy(), t_init.copy()
        dq = np.asarray(dq_init_rad, dtype=np.float64).reshape(dof).copy()
        if config.dq_prior_rad is not None:
            dq_prior = np.asarray(config.dq_prior_rad, dtype=np.float64).reshape(dof).copy()
        elif str(config.dq_prior_center).lower() == "init":
            dq_prior = dq.copy()
        else:
            dq_prior = np.zeros(dof, dtype=np.float64)
        max_abs_dq_rad = np.deg2rad(float(config.max_abs_dq_deg)) if config.max_abs_dq_deg > 0 else np.inf
        dscale = np.zeros(dof, dtype=np.float64)

        pivot_b = self.hand_spec.palm_pivot_base_m
        p_piv_init = R_init @ pivot_b + t_init

        # Build diagonal MAP prior precision matrix Lambda_prior in correlated pixel-Fisher units
        auto_ext_prior = config.use_extrinsics_prior or (mode == CalibrationMode.EXTRINSICS_ONLY and n_poses == 1)
        ref_stride = max(1.0, float(config.schedule[-1].contour_stride))
        corr_var = max(1.0, float(config.corr_length_px) / ref_stride * 2.0)
        Lambda_prior = np.zeros((ncols, ncols), dtype=np.float64)
        if opt_ext and auto_ext_prior:
            pxy = 1.0 / max(config.prior_ext_xy_std_m ** 2, 1e-8)
            pz = 1.0 / max(config.prior_ext_z_std_m ** 2, 1e-8)
            prot = 1.0 / max(np.deg2rad(config.prior_ext_rot_std_deg) ** 2, 1e-8)
            if n_poses == 1 and not (config.use_depth_residuals and depths[0] is not None):
                Lambda_prior[0, 0] = min(pxy * 0.005 * corr_var, 250.0)
                Lambda_prior[1, 1] = min(pxy * 0.005 * corr_var, 250.0)
                Lambda_prior[2, 2] = min(pz * 0.015 * corr_var, 1800.0)
                Lambda_prior[3:6, 3:6] = np.eye(3) * min(prot * 1.2 * corr_var, 3000.0)
            else:
                Lambda_prior[0, 0] = min(pxy * 0.002 * corr_var, 120.0)
                Lambda_prior[1, 1] = min(pxy * 0.002 * corr_var, 120.0)
                Lambda_prior[2, 2] = min(pz * 0.004 * corr_var, 320.0)
                Lambda_prior[3:6, 3:6] = np.eye(3) * min(prot * 0.6 * corr_var, 1500.0)

        if opt_dq and config.prior_dq_std_deg > 0:
            # Dimensionally matched assembly prior: stabilizes occluded/unexcited joints without biasing observed ones
            w_q_prior = corr_var / max(np.deg2rad(config.prior_dq_std_deg) ** 2, 1e-6)
            Lambda_prior[6 : 6 + dof, 6 : 6 + dof] = np.eye(dof) * min(w_q_prior, 2500.0)

        history: list[dict[str, Any]] = []
        JTJ_final = np.zeros((ncols, ncols), dtype=np.float64)
        JTJ_palm_final = np.zeros((6, 6), dtype=np.float64)
        sigma_px_final = 1.0
        last_stride = config.schedule[-1].contour_stride

        it_global = 0
        for stage in config.schedule:
            gxs, gys = grad_scales[float(stage.blur_sigma)]
            last_stride = stage.contour_stride
            lm_mult = float(config.lm_init_damping)
            best_stage_loss = float("inf")
            best_stage_state: dict[str, Any] | None = None
            backtracks_in_row = 0

            for _ in range(stage.max_iters):
                self.engine.set_camera_from_T_cb(R_cur, t_cur)
                JTJ = np.zeros((ncols, ncols), dtype=np.float64)
                JTJ_palm = np.zeros((6, 6), dtype=np.float64)
                JTr = np.zeros(ncols, dtype=np.float64)
                rp_all: list[np.ndarray] = []
                rf_all: list[np.ndarray] = []
                data_energy = 0.0
                n_total_samples = 0

                include_palm = opt_ext or config.include_palm_in_zeros_only
                for k in range(n_poses):
                    q_eff = (1.0 + dscale) * q_list[k] + dq
                    seg, dep = self.engine.render_seg_depth(q_eff)
                    samples = self.engine.extract_contour_samples(
                        seg,
                        dep,
                        stride=stage.contour_stride,
                        include_palm=include_palm,
                        palm_weight_scale=config.palm_weight_scale,
                    )
                    res, valid, _ = find_normal_residuals(
                        samples,
                        gxs[k],
                        gys[k],
                        search_radius=stage.search_radius_px,
                        min_grad=config.min_grad,
                        min_align_cos=config.min_align_cos,
                        prox_sigma_ratio=config.prox_sigma_ratio,
                    )
                    # Count unmatched contour samples at truncation ceiling so shrinking overlap cannot cheat loss
                    n_unmatched = int(samples["u"].size - np.count_nonzero(valid))
                    if n_unmatched > 0:
                        cap_val = _robust_energy(
                            np.array([stage.robust_k_px * config.truncation_mult * 1.1]),
                            stage.robust_k_px,
                            config.robust_kernel,
                            config.truncation_mult,
                        )[0]
                        w_unm = float(np.mean(samples["w"][~valid])) if np.any(~valid) else 1.0
                        data_energy += n_unmatched * w_unm * float(cap_val)
                        n_total_samples += n_unmatched

                    if np.any(valid):
                        J = compute_normal_jacobian(
                            self.engine,
                            samples,
                            valid,
                            R_cur,
                            t_cur,
                            q_meas_raw=q_list[k],
                            include_joints=True,
                            include_scale=opt_scale,
                        )
                        r_v = res[valid]
                        w_base = samples["w"][valid]
                        gids_v = samples["gid"][valid]
                        ar = np.abs(r_v)
                        is_p = self.engine.geom_is_palm[gids_v]
                        if is_p.any():
                            rp_all.append(ar[is_p])
                        if (~is_p).any():
                            rf_all.append(ar[~is_p])

                        rho_v = _robust_energy(ar, stage.robust_k_px, config.robust_kernel, config.truncation_mult)
                        data_energy += float(np.sum(w_base * rho_v))
                        n_total_samples += int(r_v.size)

                        w_rob = _irls_weights(ar, stage.robust_k_px, config.robust_kernel, config.truncation_mult)
                        w_tot = w_base * w_rob
                        JW = J * w_tot[:, None]
                        JTJ += JW.T @ J
                        JTr += JW.T @ r_v

                        if is_p.any():
                            Jp = J[is_p, :6]
                            JTJ_palm += (Jp * w_tot[is_p, None]).T @ Jp

                    # Optional RGB-D surface depth residual term (untruncated interior set so flat-top M-estimator energy is monotonic)
                    if config.use_depth_residuals and config.depth_weight > 0.0 and depths[k] is not None:
                        dsamp_all = self.engine.extract_depth_interior_samples(
                            seg,
                            dep,
                            depths[k],
                            stride=config.depth_stride,
                            max_residual_m=1.5,
                            include_palm=include_palm,
                        )
                        if dsamp_all["res_m"].size > 0:
                            inv_sig_d = 1.0 / max(config.depth_sigma_m, 1e-4)
                            ard_all = np.abs(dsamp_all["res_m"]) * inv_sig_d
                            rho_d = _robust_energy(ard_all, 2.0, RobustKernel.TRUNCATED_HUBER, 3.0)
                            data_energy += float(config.depth_weight) * float(np.sum(rho_d))
                            n_total_samples += int(ard_all.size)

                            inlier_d = np.abs(dsamp_all["res_m"]) <= float(config.depth_max_residual_m)
                            if np.any(inlier_d):
                                dsamp = {k_d: v_d[inlier_d] for k_d, v_d in dsamp_all.items()}
                                Jd = compute_depth_jacobian(
                                    self.engine,
                                    dsamp,
                                    R_cur,
                                    t_cur,
                                    q_meas_raw=q_list[k],
                                    include_joints=True,
                                    include_scale=opt_scale,
                                )
                                rd_norm = dsamp["res_m"] * inv_sig_d
                                Jd_norm = Jd * inv_sig_d
                                wd_rob = _irls_weights(np.abs(rd_norm), 2.0, RobustKernel.TRUNCATED_HUBER, 3.0)
                                wd_tot = float(config.depth_weight) * wd_rob
                                JdW = Jd_norm * wd_tot[:, None]
                                JTJ += JdW.T @ Jd_norm
                                JTr += JdW.T @ rd_norm

                # Add quadratic MAP prior energy for consistent trust-region acceptance
                prior_energy = 0.0
                if opt_ext and auto_ext_prior:
                    p_piv_cur = R_cur @ pivot_b + t_cur
                    err_ext = np.concatenate([p_piv_init - p_piv_cur, Rotation.from_matrix(R_cur.T @ R_init).as_rotvec()])
                    prior_energy += 0.5 * float(err_ext @ (Lambda_prior[:6, :6] @ err_ext))
                if opt_dq and config.prior_dq_std_deg > 0:
                    err_q = dq_prior - dq
                    prior_energy += 0.5 * float(err_q @ (Lambda_prior[6 : 6 + dof, 6 : 6 + dof] @ err_q))
                norm_loss = (data_energy + prior_energy) / max(n_total_samples, 1)

                # Zero-extra-render trust-region backtracking: if previous step overshot, revert & damp!
                backtracked = False
                if (
                    config.enable_backtracking
                    and best_stage_state is not None
                    and norm_loss > best_stage_loss * 1.005
                    and backtracks_in_row < 3
                ):
                    backtracks_in_row += 1
                    backtracked = True
                    lm_mult = min(128.0, lm_mult * 4.0)
                    R_cur = best_stage_state["R"].copy()
                    t_cur = best_stage_state["t"].copy()
                    dq = best_stage_state["dq"].copy()
                    dscale = best_stage_state["dscale"].copy()
                    JTJ = best_stage_state["JTJ"]
                    JTJ_palm = best_stage_state["JTJ_palm"]
                    JTr = best_stage_state["JTr"]
                    rp_all = best_stage_state["rp_all"]
                    rf_all = best_stage_state["rf_all"]
                    norm_loss = best_stage_loss
                else:
                    backtracks_in_row = 0
                    if norm_loss <= best_stage_loss:
                        best_stage_loss = norm_loss
                        best_stage_state = {
                            "R": R_cur.copy(),
                            "t": t_cur.copy(),
                            "dq": dq.copy(),
                            "dscale": dscale.copy(),
                            "JTJ": JTJ.copy(),
                            "JTJ_palm": JTJ_palm.copy(),
                            "JTr": JTr.copy(),
                            "rp_all": list(rp_all),
                            "rf_all": list(rf_all),
                        }
                    lm_mult = max(0.20, lm_mult * 0.65)

                # Add MAP prior pull
                H_sys = JTJ + Lambda_prior
                rhs = JTr.copy()
                if opt_ext and auto_ext_prior:
                    p_piv_cur = R_cur @ pivot_b + t_cur
                    err_piv = p_piv_init - p_piv_cur
                    rot_err = Rotation.from_matrix(R_cur.T @ R_init).as_rotvec()
                    rhs[:6] += Lambda_prior[:6, :6] @ np.concatenate([err_piv, rot_err])
                if opt_dq and config.prior_dq_std_deg > 0:
                    rhs[6 : 6 + dof] += Lambda_prior[6 : 6 + dof, 6 : 6 + dof] @ (dq_prior - dq)

                # LM additive + Marquardt multiplicative diagonal damping (and hard-lock inactive parameter blocks)
                lam = np.zeros(ncols, dtype=np.float64)
                lam[0:3] = (config.lm_trans_damping * lm_mult) if opt_ext else 1e12
                lam[3:6] = (config.lm_rot_damping * lm_mult) if opt_ext else 1e12
                lam[6 : 6 + dof] = (config.lm_joint_damping * lm_mult) if opt_dq else 1e12
                if opt_scale:
                    lam[6 + dof : 6 + 2 * dof] = config.lm_scale_damping * lm_mult
                if lm_mult > 1.0:
                    marq = 0.35 * (lm_mult - 1.0) * np.maximum(np.diag(JTJ), 1.0)
                    if opt_ext:
                        lam[:6] += marq[:6]
                    if opt_dq:
                        lam[6 : 6 + dof] += marq[6 : 6 + dof]
                    if opt_scale:
                        lam[6 + dof : 6 + 2 * dof] += marq[6 + dof : 6 + 2 * dof]

                # Optional freeze of severely under-observed joints during final polish
                if opt_dq and config.freeze_under_observed_joints and it_global >= 2:
                    diag_q = np.diag(JTJ[6 : 6 + dof, 6 : 6 + dof])
                    under_mask = diag_q < config.min_joint_fisher_info
                    lam[6 : 6 + dof] = np.where(under_mask, 1e12, lam[6 : 6 + dof])

                dx = np.linalg.solve(H_sys + np.diag(lam), rhs)

                if opt_ext:
                    dx[:3] = np.clip(dx[:3], -config.max_step_trans_m, config.max_step_trans_m)
                    dx[3:6] = np.clip(dx[3:6], -config.max_step_rot_rad, config.max_step_rot_rad)
                    R_cur, t_cur = perturb_T_cb_around_pivot(R_cur, t_cur, dx[:6], pivot_b)
                else:
                    dx[:6] = 0.0

                if opt_dq:
                    max_dq_rad = np.deg2rad(config.max_step_dq_deg)
                    dx[6 : 6 + dof] = np.clip(dx[6 : 6 + dof], -max_dq_rad, max_dq_rad)
                    dq_next = np.clip(dq + dx[6 : 6 + dof], -max_abs_dq_rad, max_abs_dq_rad)
                    dx[6 : 6 + dof] = dq_next - dq
                    dq = dq_next
                else:
                    dx[6 : 6 + dof] = 0.0

                if opt_scale:
                    dx[6 + dof : 6 + 2 * dof] = np.clip(
                        dx[6 + dof : 6 + 2 * dof], -config.max_step_scale, config.max_step_scale
                    )
                    dscale += dx[6 + dof : 6 + 2 * dof]

                JTJ_final = JTJ
                JTJ_palm_final = JTJ_palm
                rf_cat = np.concatenate(rf_all) if rf_all else np.array([0.0])
                rp_cat = np.concatenate(rp_all) if rp_all else np.array([0.0])
                ref_cat = rf_cat if rf_all else rp_cat
                sigma_px_final = float(np.median(ref_cat) * 1.4826)

                step_t_mm = float(np.linalg.norm(dx[:3]) * 1000.0)
                step_r_deg = float(np.rad2deg(np.linalg.norm(dx[3:6])))
                step_q_deg = float(np.rad2deg(np.max(np.abs(dx[6 : 6 + dof])))) if opt_dq else 0.0
                rec = {
                    "iter": it_global,
                    "sigma": stage.blur_sigma,
                    "search_radius": stage.search_radius_px,
                    "loss": round(float(norm_loss), 4),
                    "lm_mult": round(float(lm_mult), 3),
                    "backtracked": backtracked,
                    "palm_med_px": round(float(np.median(rp_cat)), 3),
                    "fing_med_px": round(float(np.median(rf_cat)), 3),
                    "fing_mean_px": round(float(rf_cat.mean()), 3),
                    "n_fing": int(rf_cat.size) if rf_all else 0,
                    "step_t_mm": round(step_t_mm, 3),
                    "step_r_deg": round(step_r_deg, 3),
                    "step_dq_max_deg": round(step_q_deg, 3),
                }
                history.append(rec)

                if config.verbose:
                    bt_tag = " [BT]" if backtracked else ""
                    print(
                        f"  [iter {it_global:2d} sig={stage.blur_sigma:.1f} sr={stage.search_radius_px:2d}{bt_tag}] "
                        f"loss={norm_loss:.3f} | palm={rec['palm_med_px']:.2f}px | fing={rec['fing_med_px']:.2f}px "
                        f"(mean={rec['fing_mean_px']:.2f}px, n={rec['n_fing']}) | "
                        f"|dt|={step_t_mm:.2f}mm |dr|={step_r_deg:.3f}deg |ddq|={step_q_deg:.3f}deg",
                        flush=True,
                    )

                it_global += 1
                if (
                    not backtracked
                    and stage is config.schedule[-1]
                    and step_t_mm < 0.04
                    and step_r_deg < 0.015
                    and step_q_deg < 0.02
                ):
                    break

        obs_report = analyze_observability(
            JTJ_final,
            JTJ_palm_final,
            Lambda_prior,
            sigma_px_mad=sigma_px_final,
            contour_stride=last_stride,
            corr_length_px=config.corr_length_px,
            joint_names=self.hand_spec.canonical_joint_names,
            mode=mode,
            min_joint_fisher_info=config.min_joint_fisher_info,
        )

        T_cb_opt = SE3Transform(R_cur, t_cur)
        T_bc_opt = T_cb_opt.inverse()
        return {
            "T_base_camera": T_bc_opt,
            "T_camera_base": T_cb_opt,
            "dq_0_rad": dq,
            "dq_0_deg": np.rad2deg(dq),
            "dscale": dscale if opt_scale else None,
            "observability": obs_report,
            "history": history,
        }

    def solve(
        self,
        observations: list[PoseObservation],
        *,
        T_base_camera_init: SE3Transform | None = None,
        dq_0_init_rad: np.ndarray | None = None,
        mode: CalibrationMode = CalibrationMode.JOINT_FULL,
        config: SolverConfig | None = None,
    ) -> CalibrationResult:
        """Run end-to-end calibration with optional coarse init, train/val evaluation, and ablations."""
        cfg = config or SolverConfig()
        dof = self.hand_spec.dof
        rect_obs = self.rectify_observations(observations)

        train_obs = [o for o in rect_obs if o.split != "val"]
        val_obs = [o for o in rect_obs if o.split == "val"]
        if not train_obs:
            train_obs = list(rect_obs)

        dq_init = (
            np.zeros(dof, dtype=np.float64)
            if dq_0_init_rad is None
            else np.asarray(dq_0_init_rad, dtype=np.float64).reshape(dof).copy()
        )

        if T_base_camera_init is None or cfg.force_coarse_init:
            if mode == CalibrationMode.ZEROS_ONLY:
                raise ValueError("CalibrationMode.ZEROS_ONLY requires a known T_base_camera_init.")
            if len(train_obs) == 1:
                T_bc_init = coarse_global_init_static_palm(
                    self.hand_spec,
                    train_obs[0].frame.gray,
                    train_obs[0].q_meas_raw_rad + dq_init,
                    self.intrinsics_ideal,
                    depth_m=train_obs[0].frame.depth_m,
                    verbose=cfg.verbose,
                )
            else:
                T_bc_init = coarse_global_init_from_motion(
                    self.hand_spec,
                    [o.frame.gray for o in train_obs],
                    [o.q_meas_raw_rad + dq_init for o in train_obs],
                    self.intrinsics_ideal,
                    depths_m=[o.frame.depth_m for o in train_obs],
                    verbose=cfg.verbose,
                )
        else:
            T_bc_init = T_base_camera_init

        eval_kw = dict(
            blur_sigma=cfg.eval_blur_sigma,
            search_radius_px=cfg.eval_search_radius_px,
            min_grad=cfg.min_grad,
            stride=cfg.eval_stride,
        )
        train_before = self.evaluate(train_obs, T_bc_init, dq_init, **eval_kw)
        val_before = self.evaluate(val_obs, T_bc_init, dq_init, **eval_kw) if val_obs else None

        sol = self._run_irls_core(train_obs, T_bc_init, dq_init, mode=mode, config=cfg, include_scale=False)
        T_bc_opt: SE3Transform = sol["T_base_camera"]
        T_cb_opt: SE3Transform = sol["T_camera_base"]
        dq_opt: np.ndarray = sol["dq_0_rad"]
        obs_report = sol["observability"]

        train_after = self.evaluate(train_obs, T_bc_opt, dq_opt, **eval_kw)
        val_after = self.evaluate(val_obs, T_bc_opt, dq_opt, **eval_kw) if val_obs else None

        ablations: dict[str, Any] = {}
        if cfg.run_ablations and mode == CalibrationMode.JOINT_FULL:
            quiet_cfg = SolverConfig(**{**cfg.__dict__, "verbose": False, "run_ablations": False})
            # Ablation A: fixed extrinsics
            sol_fixed = self._run_irls_core(
                train_obs, T_bc_init, dq_init, mode=CalibrationMode.ZEROS_ONLY, config=quiet_cfg, include_scale=False
            )
            ev_fixed = self.evaluate(val_obs or train_obs, T_bc_init, sol_fixed["dq_0_rad"], **eval_kw)
            ablations["fixed_extrinsics"] = {
                "dq_0_deg": [round(float(v), 3) for v in sol_fixed["dq_0_deg"]],
                "eval_fing_med_px": ev_fixed["fing_med_px"],
                "eval_fing_mean_px": ev_fixed["fing_mean_px"],
                "max_dq_diff_vs_joint_deg": round(float(np.max(np.abs(sol["dq_0_deg"] - sol_fixed["dq_0_deg"]))), 3),
            }
            # Ablation B: joint scale factor test
            sol_scale = self._run_irls_core(
                train_obs, T_bc_init, dq_init, mode=CalibrationMode.JOINT_FULL, config=quiet_cfg, include_scale=True
            )
            ev_scale = self.evaluate(
                val_obs or train_obs, sol_scale["T_base_camera"], sol_scale["dq_0_rad"], dscale=sol_scale["dscale"], **eval_kw
            )
            ablations["with_joint_scale"] = {
                "scale_dev_pct": [round(float(v * 100.0), 2) for v in sol_scale["dscale"]],
                "max_scale_dev_pct": round(float(np.max(np.abs(sol_scale["dscale"])) * 100.0), 3),
                "eval_fing_med_px": ev_scale["fing_med_px"],
                "eval_fing_mean_px": ev_scale["fing_mean_px"],
            }

        # Repeatability check if first and last pose share the same commanded pose
        repeatability: dict[str, Any] = {}
        if len(rect_obs) >= 2 and rect_obs[0].q_cmd_cad_rad is not None and rect_obs[-1].q_cmd_cad_rad is not None:
            if float(np.max(np.abs(rect_obs[0].q_cmd_cad_rad - rect_obs[-1].q_cmd_cad_rad))) < 1e-4:
                dq_enc_deg = np.rad2deg(rect_obs[-1].q_meas_raw_rad - rect_obs[0].q_meas_raw_rad)
                img_rms = float(
                    np.sqrt(np.mean((rect_obs[-1].frame.gray.astype(np.float32) - rect_obs[0].frame.gray.astype(np.float32)) ** 2))
                )
                repeatability = {
                    "pose_first": rect_obs[0].name,
                    "pose_last": rect_obs[-1].name,
                    "encoder_diff_max_deg": round(float(np.max(np.abs(dq_enc_deg))), 3),
                    "encoder_diff_mean_deg": round(float(np.mean(np.abs(dq_enc_deg))), 3),
                    "image_rms_luma_diff": round(img_rms, 3),
                }

        d_pos_mm, d_rot_deg = T_bc_opt.delta_to(T_bc_init)
        return CalibrationResult(
            mode=mode,
            T_base_camera=T_bc_opt,
            T_camera_base=T_cb_opt,
            joint_names=self.hand_spec.canonical_joint_names,
            dq_0_rad=dq_opt,
            dq_0_deg=np.rad2deg(dq_opt),
            dq_0_std_deg=np.asarray(obs_report.dq_0_std_deg, dtype=np.float64),
            dscale=sol["dscale"],
            observability=obs_report,
            train_before=train_before,
            train_after=train_after,
            val_before=val_before,
            val_after=val_after,
            ablations=ablations,
            repeatability=repeatability,
            delta_ext_pos_mm=round(d_pos_mm, 3),
            delta_ext_rot_deg=round(d_rot_deg, 4),
            history=sol["history"],
            metadata={
                "hand_name": self.hand_spec.name,
                "hand_side": self.hand_spec.side,
                "base_frame": self.hand_spec.base_frame,
                "model_path": str(self.hand_spec.model_path),
                "model_sha256": self.hand_spec.model_sha256(),
                "num_train_poses": len(train_obs),
                "num_val_poses": len(val_obs),
            },
        )
