"""Simultaneous M-camera (6M + N)-DoF Schur-complement bundle adjustment solver."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from dex_hand_eye_calib.core.jacobians import compute_depth_jacobian, compute_normal_jacobian
from dex_hand_eye_calib.core.matching import find_normal_residuals, precompute_multiscale_gradients
from dex_hand_eye_calib.core.observability import analyze_multiview_observability
from dex_hand_eye_calib.core.pinhole import perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.solver import (
    HandEyeCalibrationSolver,
    _irls_weights,
    _robust_energy,
)
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    MultiViewCalibrationResult,
    PoseObservation,
    RobustKernel,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def compute_pairwise_camera_transforms(
    camera_ids: tuple[str, ...] | list[str],
    T_base_cameras: list[SE3Transform],
) -> dict[str, dict[str, Any]]:
    """Compute exact pairwise relative transforms T_camA_camB, baseline (mm), and optical-axis angle (deg)."""
    pairwise: dict[str, dict[str, Any]] = {}
    m = len(camera_ids)
    for i in range(m):
        id_a, T_ba = str(camera_ids[i]), T_base_cameras[i]
        for j in range(i + 1, m):
            id_b, T_bb = str(camera_ids[j]), T_base_cameras[j]
            T_ab = T_ba.inverse().compose(T_bb)
            baseline_mm = float(np.linalg.norm(T_ab.t) * 1000.0)
            za = T_ba.R[:, 2]
            zb = T_bb.R[:, 2]
            angle_deg = math.degrees(math.acos(float(np.clip(np.dot(za, zb), -1.0, 1.0))))
            pairwise[f"{id_a}_to_{id_b}"] = {
                "from_camera": id_a,
                "to_camera": id_b,
                "baseline_mm": round(baseline_mm, 3),
                "optical_axis_angle_deg": round(angle_deg, 3),
                "T_camA_camB": T_ab.to_dict(),
            }
    return pairwise


def _solve_block_arrow_schur(
    JTJ: np.ndarray,
    Lambda_prior: np.ndarray,
    lam_diag: np.ndarray,
    rhs: np.ndarray,
    num_cameras: int,
    dof: int,
) -> np.ndarray:
    """Solve (JTJ + Lambda_prior + diag(lam_diag)) dx = rhs in O(M * 6^3 + N^3) via exact block Schur complement."""
    M = int(num_cameras)
    H = JTJ + Lambda_prior + np.diag(lam_diag)
    S_q = H[6 * M : 6 * M + dof, 6 * M : 6 * M + dof].copy()
    rhs_q = rhs[6 * M : 6 * M + dof].copy()

    A_blocks: list[np.ndarray] = []
    g_blocks: list[np.ndarray] = []
    for c in range(M):
        c0, c1 = 6 * c, 6 * c + 6
        D_c = H[c0:c1, c0:c1]
        B_c = H[c0:c1, 6 * M : 6 * M + dof]
        r_ec = rhs[c0:c1]
        # Solve D_c [A_c | g_c] = [B_c | r_ec] in one 6x(N+1) LAPACK call
        aug = np.column_stack([B_c, r_ec])
        sol = np.linalg.solve(D_c, aug)
        A_c = sol[:, :dof]
        g_c = sol[:, dof]
        S_q -= B_c.T @ A_c
        rhs_q -= B_c.T @ g_c
        A_blocks.append(A_c)
        g_blocks.append(g_c)

    S_q = 0.5 * (S_q + S_q.T)
    dx_q = np.linalg.solve(S_q, rhs_q)
    dx = np.zeros(6 * M + dof, dtype=np.float64)
    dx[6 * M : 6 * M + dof] = dx_q
    for c in range(M):
        dx[6 * c : 6 * c + 6] = g_blocks[c] - A_blocks[c] @ dx_q
    return dx


class MultiViewCalibrationSolver:
    """Simultaneous M-camera SE(3)^M x R^N multi-scale IRLS-LM bundle adjustment engine."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        intrinsics_by_cam: list[CameraIntrinsics],
        *,
        camera_ids: tuple[str, ...] | list[str] | None = None,
        enable_rgb: bool = False,
        occluding_depth_thresh_m: float = 0.004,
    ) -> None:
        if not intrinsics_by_cam:
            raise ValueError("MultiViewCalibrationSolver requires at least 1 camera.")
        self.hand_spec = hand_spec
        self.num_cameras = len(intrinsics_by_cam)
        self.camera_ids = (
            tuple(str(cid) for cid in camera_ids)
            if camera_ids is not None
            else tuple(f"cam_{i}" for i in range(self.num_cameras))
        )
        if len(self.camera_ids) != self.num_cameras:
            raise ValueError("Length of camera_ids must match intrinsics_by_cam.")
        self.solvers = [
            HandEyeCalibrationSolver(
                hand_spec,
                intr,
                enable_rgb=enable_rgb,
                occluding_depth_thresh_m=occluding_depth_thresh_m,
            )
            for intr in intrinsics_by_cam
        ]

    def close(self) -> None:
        for s in self.solvers:
            s.close()

    def __enter__(self) -> MultiViewCalibrationSolver:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def solve(
        self,
        observations_by_cam: list[list[PoseObservation]],
        *,
        T_base_camera_inits: list[SE3Transform | None] | None = None,
        dq_0_init_rad: np.ndarray | None = None,
        config: SolverConfig | None = None,
        T_base_camera_before_eval: list[SE3Transform] | None = None,
        dq_0_before_eval_rad: np.ndarray | None = None,
    ) -> MultiViewCalibrationResult:
        """Jointly solve all M cameras' SE(3) extrinsics and shared N-DoF joint zero offsets `dq_0`."""
        M = self.num_cameras
        if len(observations_by_cam) != M:
            raise ValueError(f"Expected {M} observation lists, got {len(observations_by_cam)}.")
        dof = self.hand_spec.dof
        ncols = 6 * M + dof
        pivot_b = self.hand_spec.palm_pivot_base_m

        mean_fx = float(np.mean([s.intrinsics_ideal.fx for s in self.solvers]))
        has_any_depth = any(any(o.frame.depth_m is not None for o in obs_c) for obs_c in observations_by_cam)
        cfg = config or SolverConfig.for_intrinsics(mean_fx, use_depth=has_any_depth)

        rect_by_cam = [s.rectify_observations(obs) for s, obs in zip(self.solvers, observations_by_cam)]
        train_by_cam = [[o for o in r if o.split != "val"] or list(r) for r in rect_by_cam]
        val_by_cam = [[o for o in r if o.split == "val"] for r in rect_by_cam]
        n_poses = len(train_by_cam[0])
        for c in range(1, M):
            if len(train_by_cam[c]) != n_poses:
                raise ValueError(
                    f"Synchronized multi-view solve requires identical train pose counts across cameras; "
                    f"{self.camera_ids[0]}={n_poses} vs {self.camera_ids[c]}={len(train_by_cam[c])}."
                )

        dq_init = (
            np.zeros(dof, dtype=np.float64)
            if dq_0_init_rad is None
            else np.asarray(dq_0_init_rad, dtype=np.float64).reshape(dof).copy()
        )

        # Initialize or bootstrap per-camera extrinsics if missing or forced
        inits_in = list(T_base_camera_inits) if T_base_camera_inits is not None else [None] * M
        T_inits: list[SE3Transform] = []
        for c in range(M):
            T_c = inits_in[c]
            if T_c is None or cfg.force_coarse_init:
                boot_cfg = SolverConfig.for_intrinsics(
                    self.solvers[c].intrinsics_ideal.fx,
                    fast_online=True,
                    use_depth=any(o.frame.depth_m is not None for o in train_by_cam[c]),
                    depth_weight=cfg.depth_weight if cfg.use_depth_residuals else 0.0,
                    run_ablations=False,
                    verbose=cfg.verbose,
                    force_coarse_init=True,
                )
                boot_res = self.solvers[c].solve(
                    train_by_cam[c],
                    T_base_camera_init=None,
                    dq_0_init_rad=dq_init,
                    mode=CalibrationMode.EXTRINSICS_ONLY,
                    config=boot_cfg,
                )
                T_inits.append(boot_res.T_base_camera)
            else:
                T_inits.append(T_c)

        eval_kw = dict(
            blur_sigma=cfg.eval_blur_sigma,
            search_radius_px=cfg.eval_search_radius_px,
            min_grad=cfg.min_grad,
            stride=cfg.eval_stride,
        )
        T_bef = T_base_camera_before_eval if T_base_camera_before_eval is not None else T_inits
        dq_bef = (
            np.asarray(dq_0_before_eval_rad, dtype=np.float64).reshape(dof).copy()
            if dq_0_before_eval_rad is not None
            else dq_init
        )
        train_before_list = [s.evaluate(tr, T0, dq_bef, **eval_kw) for s, tr, T0 in zip(self.solvers, train_by_cam, T_bef)]
        val_before_list = [
            (s.evaluate(va, T0, dq_bef, **eval_kw) if va else None)
            for s, va, T0 in zip(self.solvers, val_by_cam, T_bef)
        ]

        sigmas = tuple(st.blur_sigma for st in cfg.schedule)
        grad_scales_by_cam = [
            precompute_multiscale_gradients([o.frame.gray for o in tr], sigmas)
            for tr in train_by_cam
        ]
        q_list = [o.q_meas_raw_rad for o in train_by_cam[0]]

        R_cur = [T0.inverse().R.copy() for T0 in T_inits]
        t_cur = [T0.inverse().t.copy() for T0 in T_inits]
        dq = dq_init.copy()
        if cfg.dq_prior_rad is not None:
            dq_prior = np.asarray(cfg.dq_prior_rad, dtype=np.float64).reshape(dof).copy()
        elif str(cfg.dq_prior_center).lower() == "init":
            dq_prior = dq_init.copy()
        else:
            dq_prior = np.zeros(dof, dtype=np.float64)
        max_abs_dq_rad = np.deg2rad(float(cfg.max_abs_dq_deg)) if cfg.max_abs_dq_deg > 0 else np.inf

        ref_stride = max(1.0, float(cfg.schedule[-1].contour_stride))
        corr_var = max(1.0, float(cfg.corr_length_px) / ref_stride * 2.0)
        Lambda_prior = np.zeros((ncols, ncols), dtype=np.float64)
        if cfg.prior_dq_std_deg > 0:
            w_q_prior = corr_var / max(np.deg2rad(cfg.prior_dq_std_deg) ** 2, 1e-6)
            Lambda_prior[6 * M :, 6 * M :] = np.eye(dof) * min(w_q_prior * M, 3500.0)

        JTJ_final = np.zeros((ncols, ncols), dtype=np.float64)
        JTJ_palm_by_cam = [np.zeros((6, 6), dtype=np.float64) for _ in range(M)]
        sigma_px_final = 1.0
        last_stride = cfg.schedule[-1].contour_stride
        history: list[dict[str, Any]] = []
        it_global = 0
        use_dep = bool(cfg.use_depth_residuals and cfg.depth_weight > 0.0)

        for stage in cfg.schedule:
            last_stride = stage.contour_stride
            lm_mult = float(cfg.lm_init_damping)
            best_stage_loss = float("inf")
            best_stage_state: dict[str, Any] | None = None
            backtracks_in_row = 0

            for _ in range(stage.max_iters):
                JTJ = np.zeros((ncols, ncols), dtype=np.float64)
                JTr = np.zeros(ncols, dtype=np.float64)
                JTJ_palm_iter = [np.zeros((6, 6), dtype=np.float64) for _ in range(M)]
                rp_all: list[np.ndarray] = []
                rf_all: list[np.ndarray] = []
                rd_all_mm: list[np.ndarray] = []
                cam_fing_meds: list[float] = []
                data_energy = 0.0
                n_total_samples = 0

                for c in range(M):
                    self.solvers[c].engine.set_camera_from_T_cb(R_cur[c], t_cur[c])
                    gxs, gys = grad_scales_by_cam[c][float(stage.blur_sigma)]
                    depths_c = [o.frame.depth_m for o in train_by_cam[c]]
                    rf_c: list[np.ndarray] = []
                    c0, c1 = 6 * c, 6 * c + 6

                    for k in range(n_poses):
                        q_eff = q_list[k] + dq
                        seg, dep = self.solvers[c].engine.render_seg_depth(q_eff)
                        samples = self.solvers[c].engine.extract_contour_samples(
                            seg,
                            dep,
                            stride=stage.contour_stride,
                            include_palm=True,
                            palm_weight_scale=cfg.palm_weight_scale,
                        )
                        res, valid, _ = find_normal_residuals(
                            samples,
                            gxs[k],
                            gys[k],
                            search_radius=stage.search_radius_px,
                            min_grad=cfg.min_grad,
                            min_align_cos=cfg.min_align_cos,
                            prox_sigma_ratio=cfg.prox_sigma_ratio,
                        )
                        n_unm = int(samples["u"].size - np.count_nonzero(valid))
                        if n_unm > 0:
                            cap_val = _robust_energy(
                                np.array([stage.robust_k_px * cfg.truncation_mult * 1.1]),
                                stage.robust_k_px,
                                cfg.robust_kernel,
                                cfg.truncation_mult,
                            )[0]
                            w_unm = float(np.mean(samples["w"][~valid])) if np.any(~valid) else 1.0
                            data_energy += n_unm * w_unm * float(cap_val)
                            n_total_samples += n_unm

                        if np.any(valid):
                            J = compute_normal_jacobian(
                                self.solvers[c].engine,
                                samples,
                                valid,
                                R_cur[c],
                                t_cur[c],
                                q_meas_raw=q_list[k],
                                include_joints=True,
                                include_scale=False,
                            )
                            r_v = res[valid]
                            w_base = samples["w"][valid]
                            gids_v = samples["gid"][valid]
                            ar = np.abs(r_v)
                            is_p = self.solvers[c].engine.geom_is_palm[gids_v]
                            if is_p.any():
                                rp_all.append(ar[is_p])
                            if (~is_p).any():
                                rf_all.append(ar[~is_p])
                                rf_c.append(ar[~is_p])

                            rho_v = _robust_energy(ar, stage.robust_k_px, cfg.robust_kernel, cfg.truncation_mult)
                            data_energy += float(np.sum(w_base * rho_v))
                            n_total_samples += int(r_v.size)

                            w_rob = _irls_weights(ar, stage.robust_k_px, cfg.robust_kernel, cfg.truncation_mult)
                            w_tot = w_base * w_rob
                            Je = J[:, :6]
                            Jq = J[:, 6:]
                            JeW = Je * w_tot[:, None]
                            JqW = Jq * w_tot[:, None]
                            JTJ[c0:c1, c0:c1] += JeW.T @ Je
                            JTJ[c0:c1, 6 * M :] += JeW.T @ Jq
                            JTJ[6 * M :, c0:c1] += JqW.T @ Je
                            JTJ[6 * M :, 6 * M :] += JqW.T @ Jq
                            JTr[c0:c1] += JeW.T @ r_v
                            JTr[6 * M :] += JqW.T @ r_v
                            if is_p.any():
                                Jp = Je[is_p]
                                JTJ_palm_iter[c] += (Jp * w_tot[is_p, None]).T @ Jp

                        if use_dep and depths_c[k] is not None:
                            dsamp_all = self.solvers[c].engine.extract_depth_interior_samples(
                                seg,
                                dep,
                                depths_c[k],
                                stride=cfg.depth_stride,
                                max_residual_m=1.5,
                                include_palm=True,
                            )
                            if dsamp_all["res_m"].size > 0:
                                inv_sig_d = 1.0 / max(cfg.depth_sigma_m, 1e-4)
                                ard_all = np.abs(dsamp_all["res_m"]) * inv_sig_d
                                rho_d = _robust_energy(ard_all, 2.0, RobustKernel.TRUNCATED_HUBER, 3.0)
                                data_energy += float(cfg.depth_weight) * float(np.sum(rho_d))
                                n_total_samples += int(ard_all.size)

                                inlier_d = np.abs(dsamp_all["res_m"]) <= float(cfg.depth_max_residual_m)
                                if np.any(inlier_d):
                                    dsamp = {k_d: v_d[inlier_d] for k_d, v_d in dsamp_all.items()}
                                    Jd = compute_depth_jacobian(
                                        self.solvers[c].engine,
                                        dsamp,
                                        R_cur[c],
                                        t_cur[c],
                                        q_meas_raw=q_list[k],
                                        include_joints=True,
                                        include_scale=False,
                                    )
                                    rd_norm = dsamp["res_m"] * inv_sig_d
                                    Jd_norm = Jd * inv_sig_d
                                    wd_rob = _irls_weights(np.abs(rd_norm), 2.0, RobustKernel.TRUNCATED_HUBER, 3.0)
                                    wd_tot = float(cfg.depth_weight) * wd_rob
                                    Jde = Jd_norm[:, :6]
                                    Jdq = Jd_norm[:, 6:]
                                    JdeW = Jde * wd_tot[:, None]
                                    JdqW = Jdq * wd_tot[:, None]
                                    JTJ[c0:c1, c0:c1] += JdeW.T @ Jde
                                    JTJ[c0:c1, 6 * M :] += JdeW.T @ Jdq
                                    JTJ[6 * M :, c0:c1] += JdqW.T @ Jde
                                    JTJ[6 * M :, 6 * M :] += JdqW.T @ Jdq
                                    JTr[c0:c1] += JdeW.T @ rd_norm
                                    JTr[6 * M :] += JdqW.T @ rd_norm
                                    rd_all_mm.append(np.abs(dsamp["res_m"]) * 1000.0)
                                    is_pd = self.solvers[c].engine.geom_is_palm[dsamp["gid"]]
                                    if is_pd.any():
                                        Jdp = Jde[is_pd]
                                        JTJ_palm_iter[c] += (Jdp * wd_tot[is_pd, None]).T @ Jdp
                    cam_fing_meds.append(float(np.median(np.concatenate(rf_c))) if rf_c else 0.0)

                prior_energy = 0.0
                if cfg.prior_dq_std_deg > 0:
                    err_q = dq_prior - dq
                    prior_energy += 0.5 * float(err_q @ (Lambda_prior[6 * M :, 6 * M :] @ err_q))
                norm_loss = (data_energy + prior_energy) / max(n_total_samples, 1)

                backtracked = False
                if (
                    cfg.enable_backtracking
                    and best_stage_state is not None
                    and norm_loss > best_stage_loss * 1.005
                    and backtracks_in_row < 3
                ):
                    backtracks_in_row += 1
                    backtracked = True
                    lm_mult = min(128.0, lm_mult * 4.0)
                    R_cur = [Rm.copy() for Rm in best_stage_state["R"]]
                    t_cur = [tv.copy() for tv in best_stage_state["t"]]
                    dq = best_stage_state["dq"].copy()
                    JTJ = best_stage_state["JTJ"]
                    JTr = best_stage_state["JTr"]
                    JTJ_palm_iter = best_stage_state["JTJ_palm_iter"]
                    rp_all = best_stage_state["rp_all"]
                    rf_all = best_stage_state["rf_all"]
                    rd_all_mm = best_stage_state["rd_all_mm"]
                    cam_fing_meds = best_stage_state["cam_fing_meds"]
                    norm_loss = best_stage_loss
                else:
                    backtracks_in_row = 0
                    if norm_loss <= best_stage_loss:
                        best_stage_loss = norm_loss
                        best_stage_state = {
                            "R": [Rm.copy() for Rm in R_cur],
                            "t": [tv.copy() for tv in t_cur],
                            "dq": dq.copy(),
                            "JTJ": JTJ.copy(),
                            "JTr": JTr.copy(),
                            "JTJ_palm_iter": [Pm.copy() for Pm in JTJ_palm_iter],
                            "rp_all": list(rp_all),
                            "rf_all": list(rf_all),
                            "rd_all_mm": list(rd_all_mm),
                            "cam_fing_meds": list(cam_fing_meds),
                        }
                    lm_mult = max(0.20, lm_mult * 0.65)

                rhs = JTr.copy()
                if cfg.prior_dq_std_deg > 0:
                    rhs[6 * M :] += Lambda_prior[6 * M :, 6 * M :] @ (dq_prior - dq)

                lam = np.zeros(ncols, dtype=np.float64)
                for c in range(M):
                    lam[6 * c : 6 * c + 3] = cfg.lm_trans_damping * lm_mult
                    lam[6 * c + 3 : 6 * c + 6] = cfg.lm_rot_damping * lm_mult
                lam[6 * M :] = cfg.lm_joint_damping * lm_mult
                if lm_mult > 1.0:
                    lam += 0.35 * (lm_mult - 1.0) * np.maximum(np.diag(JTJ), 1.0)

                if cfg.freeze_under_observed_joints and it_global >= 2:
                    diag_q = np.diag(JTJ[6 * M :, 6 * M :])
                    under_mask = diag_q < cfg.min_joint_fisher_info
                    lam[6 * M :] = np.where(under_mask, 1e12, lam[6 * M :])

                dx = _solve_block_arrow_schur(JTJ, Lambda_prior, lam, rhs, M, dof)
                max_step_t_mm = 0.0
                max_step_r_deg = 0.0
                for c in range(M):
                    dxc = dx[6 * c : 6 * c + 6].copy()
                    dxc[:3] = np.clip(dxc[:3], -cfg.max_step_trans_m, cfg.max_step_trans_m)
                    dxc[3:6] = np.clip(dxc[3:6], -cfg.max_step_rot_rad, cfg.max_step_rot_rad)
                    R_cur[c], t_cur[c] = perturb_T_cb_around_pivot(R_cur[c], t_cur[c], dxc, pivot_b)
                    max_step_t_mm = max(max_step_t_mm, float(np.linalg.norm(dxc[:3]) * 1000.0))
                    max_step_r_deg = max(max_step_r_deg, float(np.rad2deg(np.linalg.norm(dxc[3:6]))))

                max_dq_rad = np.deg2rad(cfg.max_step_dq_deg)
                dxq = np.clip(dx[6 * M :], -max_dq_rad, max_dq_rad)
                dq_next = np.clip(dq + dxq, -max_abs_dq_rad, max_abs_dq_rad)
                dxq = dq_next - dq
                dq = dq_next
                step_q_deg = float(np.rad2deg(np.max(np.abs(dxq))))

                JTJ_final = JTJ
                JTJ_palm_by_cam = JTJ_palm_iter
                rf_cat = np.concatenate(rf_all) if rf_all else np.array([0.0])
                rp_cat = np.concatenate(rp_all) if rp_all else np.array([0.0])
                cur_f_med = float(np.median(rf_cat))
                sigma_px_final = float(np.median(rf_cat if rf_all else rp_cat) * 1.4826)
                dep_med_mm = round(float(np.median(np.concatenate(rd_all_mm))), 3) if rd_all_mm else None

                rec = {
                    "iter": it_global,
                    "sigma": stage.blur_sigma,
                    "search_radius": stage.search_radius_px,
                    "loss": round(float(norm_loss), 4),
                    "lm_mult": round(float(lm_mult), 3),
                    "backtracked": backtracked,
                    "palm_med_px": round(float(np.median(rp_cat)), 3),
                    "fing_med_px": round(cur_f_med, 3),
                    "depth_med_mm": dep_med_mm,
                    "per_cam_fing_med_px": [round(v, 3) for v in cam_fing_meds],
                    "step_t_mm": round(max_step_t_mm, 3),
                    "step_r_deg": round(max_step_r_deg, 3),
                    "step_dq_max_deg": round(step_q_deg, 3),
                }
                history.append(rec)
                if cfg.verbose:
                    per_c_str = "/".join(f"{v:.2f}" for v in cam_fing_meds)
                    dep_str = f" | dep={dep_med_mm:.2f}mm" if dep_med_mm is not None else ""
                    bt_tag = " [BT]" if backtracked else ""
                    print(
                        f"  [mv-iter {it_global:2d} sig={stage.blur_sigma:.2f} sr={stage.search_radius_px:2d}{bt_tag}] "
                        f"loss={norm_loss:.3f} | palm={rec['palm_med_px']:.2f}px | "
                        f"fing(all)={rec['fing_med_px']:.2f}px (cams={per_c_str}px){dep_str} | "
                        f"|dt|={max_step_t_mm:.2f}mm |dr|={max_step_r_deg:.3f}deg |ddq|={step_q_deg:.3f}deg",
                        flush=True,
                    )
                it_global += 1
                if (
                    not backtracked
                    and stage is cfg.schedule[-1]
                    and max_step_t_mm < 0.04
                    and max_step_r_deg < 0.015
                    and step_q_deg < 0.02
                ):
                    break

        obs_reports, cond_q_schur, dq_std_deg = analyze_multiview_observability(
            JTJ_final,
            JTJ_palm_by_cam,
            Lambda_prior,
            num_cameras=M,
            sigma_px_mad=sigma_px_final,
            contour_stride=last_stride,
            corr_length_px=cfg.corr_length_px,
            joint_names=self.hand_spec.canonical_joint_names,
            min_joint_fisher_info=cfg.min_joint_fisher_info,
        )

        per_cam_results: list[CalibrationResult] = []
        T_bc_opts: list[SE3Transform] = []
        for c in range(M):
            T_cb_opt = SE3Transform(R_cur[c], t_cur[c])
            T_bc_opt = T_cb_opt.inverse()
            T_bc_opts.append(T_bc_opt)
            tr_after = self.solvers[c].evaluate(train_by_cam[c], T_bc_opt, dq, **eval_kw)
            va_after = self.solvers[c].evaluate(val_by_cam[c], T_bc_opt, dq, **eval_kw) if val_by_cam[c] else None
            dp_mm, dr_deg = T_bc_opt.delta_to(T_bef[c])
            per_cam_results.append(
                CalibrationResult(
                    mode=CalibrationMode.JOINT_FULL,
                    T_base_camera=T_bc_opt,
                    T_camera_base=T_cb_opt,
                    joint_names=self.hand_spec.canonical_joint_names,
                    dq_0_rad=dq.copy(),
                    dq_0_deg=np.rad2deg(dq),
                    dq_0_std_deg=dq_std_deg.copy(),
                    dscale=None,
                    observability=obs_reports[c],
                    train_before=train_before_list[c],
                    train_after=tr_after,
                    val_before=val_before_list[c],
                    val_after=va_after,
                    ablations={},
                    repeatability={},
                    delta_ext_pos_mm=round(dp_mm, 3),
                    delta_ext_rot_deg=round(dr_deg, 4),
                    history=history,
                    metadata={
                        "camera_id": self.camera_ids[c],
                        "hand_name": self.hand_spec.name,
                        "hand_side": self.hand_spec.side,
                        "base_frame": self.hand_spec.base_frame,
                        "model_path": str(self.hand_spec.model_path),
                        "model_sha256": self.hand_spec.model_sha256(),
                        "num_train_poses": len(train_by_cam[c]),
                        "num_val_poses": len(val_by_cam[c]),
                        "multiview_cameras": M,
                    },
                )
            )

        pairwise = compute_pairwise_camera_transforms(self.camera_ids, T_bc_opts)
        return MultiViewCalibrationResult(
            camera_ids=self.camera_ids,
            per_camera_results=per_cam_results,
            joint_names=self.hand_spec.canonical_joint_names,
            dq_0_rad=dq.copy(),
            dq_0_deg=np.rad2deg(dq),
            dq_0_std_deg=dq_std_deg.copy(),
            joint_schur_condition_number=round(float(cond_q_schur), 3),
            pairwise_transforms=pairwise,
            history=history,
            metadata={
                "hand_name": self.hand_spec.name,
                "num_cameras": M,
                "total_dof": ncols,
                "num_train_poses": n_poses,
                "num_val_poses": len(val_by_cam[0]),
            },
        )
