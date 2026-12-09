"""General N-DoF Optimal Experimental Design (A-Optimal Next-Best-Pose) & Closed-Loop Active Calibration.

Unifies single-camera (6 + N)-DoF and multi-camera (6M + N)-DoF active pose selection ("边采集边估计"):
  1. `FastFisherBank`: Quarter-res MuJoCo normal-edge + RGB-D depth Fisher prediction & candidate cache (~50x speedup).
  2. Cholesky triangular-solve A-optimal submodular batch selection:
       tr(W * H^-1) = || L^-1 * diag(sqrt(W)) ||_F^2  where H = L L^T,
     with model-agnostic `finger_groups` error weighting and per-joint identifiability boost.
  3. Collision-verified candidate pool generation for both 21-DoF Revo3 and arbitrary N-DoF URDF/MJCF hands.
  4. Nearest-neighbor collision-aware minimum-travel pose ordering & safe `open_pose` detour insertion.
  5. Hardware-free simulated closed-loop benchmark & live multi-camera hardware closed-loop orchestrator.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from scipy.linalg import cho_factor, solve_triangular

from dex_hand_eye_calib.core.jacobians import compute_depth_jacobian, compute_normal_jacobian
from dex_hand_eye_calib.core.multiview import MultiViewCalibrationSolver
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver, downsample_observations_2x
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    MultiViewCalibrationResult,
    PoseObservation,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.models.hand_spec import HandModelSpec
from dex_hand_eye_calib.models.pose_planner import CalibrationPose
from dex_hand_eye_calib.models.safety import HandSafetyChecker


@dataclass
class ClosedLoopConfig:
    """Hyperparameters for closed-loop active Next-Best-Pose calibration."""

    optimize_joints: bool = True
    max_rounds: int = 3
    min_rounds: int = 1
    batch_size: int = 6
    thumb_priority: float = 2.4
    min_pose_sep_deg: float = 10.0
    stop_ddq_deg: float = 0.12
    stop_dext_mm: float = 0.25
    stop_dext_deg: float = 0.15
    stop_max_std_deg: float = 0.18
    depth_weight: float = 0.25
    move_s: float = 0.95
    settle_s: float = 0.22
    avg_frames: int = 5
    global_init: bool = False
    verbose: bool = True


def _weighted_inv_trace_cholesky(H_mat: np.ndarray, sqrt_w: np.ndarray) -> float:
    """Compute tr(diag(w) * H^-1) = || L^-1 * diag(sqrt_w) ||_F^2 via Cholesky triangular solve."""
    try:
        L, _ = cho_factor(0.5 * (H_mat + H_mat.T), lower=True, check_finite=False)
        # Only columns with sqrt_w > 0 contribute to the weighted trace
        active = sqrt_w > 0.0
        if not np.any(active):
            return 0.0
        rhs = np.zeros((H_mat.shape[0], int(np.count_nonzero(active))), dtype=np.float64)
        rhs[active, np.arange(rhs.shape[1])] = sqrt_w[active]
        Y = solve_triangular(L, rhs, lower=True, check_finite=False)
        return float(np.sum(Y * Y))
    except np.linalg.LinAlgError:
        inv_H = np.linalg.pinv(0.5 * (H_mat + H_mat.T))
        return float(np.sum((sqrt_w * sqrt_w) * np.diag(inv_H)))


class FastFisherBank:
    """Quarter-res MuJoCo Fisher Information engine bank + candidate pose cache (supports 1..M cameras)."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        native_intrinsics: list[CameraIntrinsics],
        has_depth_by_cam: list[bool] | None = None,
        *,
        depth_weight: float = 0.25,
        target_width: int = 320,
    ) -> None:
        self.hand_spec = hand_spec
        self.M = len(native_intrinsics)
        self.has_depth = list(has_depth_by_cam) if has_depth_by_cam is not None else [False] * self.M
        self.depth_weight = float(depth_weight)
        self.engines: list[MuJoCoContourEngine] = []
        self.scale2: list[float] = []
        for intr in native_intrinsics:
            div = max(1, int(round(intr.width / float(target_width))))
            w_f = max(120, intr.width // div)
            h_f = max(90, intr.height // div)
            f_id = 0.5 * (intr.fx + intr.fy) / div
            intr_f = CameraIntrinsics(
                width=w_f,
                height=h_f,
                fx=f_id,
                fy=f_id,
                cx=(w_f - 1) / 2.0,
                cy=(h_f - 1) / 2.0,
                dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
                distortion_model="none",
            )
            self.engines.append(MuJoCoContourEngine(hand_spec, intr_f, enable_rgb=False))
            self.scale2.append(float(div * div))
        self._cache_T: list[SE3Transform] | None = None
        self._cache_inc_joints: bool | None = None
        self._cache_cand: dict[str, np.ndarray] = {}

    def close(self) -> None:
        for eng in self.engines:
            eng.close()

    def __enter__(self) -> FastFisherBank:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def pose_H(
        self,
        T_cb_list: list[SE3Transform],
        q_cad: np.ndarray,
        *,
        include_joints: bool = True,
    ) -> np.ndarray:
        """Predict (6M + N)x(6M + N) or (6M)x(6M) normal-edge + interior-depth Fisher Information H(q)."""
        dof = self.hand_spec.dof
        dim = (6 * self.M + dof) if include_joints else (6 * self.M)
        H_mv = np.zeros((dim, dim), dtype=np.float64)
        for c, eng in enumerate(self.engines):
            R_cb, t_cb = T_cb_list[c].R, T_cb_list[c].t
            eng.set_camera_from_T_cb(R_cb, t_cb)
            seg, dep = eng.render_seg_depth(q_cad)
            samples = eng.extract_contour_samples(seg, dep, stride=1, include_palm=True, palm_weight_scale=1.6)
            n = len(samples["u"])
            sub_dim = (6 + dof) if include_joints else 6
            Hc = np.zeros((sub_dim, sub_dim), dtype=np.float64)
            if n > 0:
                valid = np.ones(n, dtype=bool)
                J = compute_normal_jacobian(
                    eng, samples, valid, R_cb, t_cb, q_meas_raw=q_cad, include_joints=include_joints, include_scale=False
                )
                if not include_joints:
                    J = J[:, :6]
                w = samples["w"] * self.scale2[c]
                Hc += (J * w[:, None]).T @ J
            if self.has_depth[c] and self.depth_weight > 0.0:
                dsamp = eng.extract_depth_interior_samples(
                    seg, dep, dep, stride=3, max_residual_m=0.02, include_palm=True
                )
                if dsamp["u"].size > 0:
                    Jd = compute_depth_jacobian(
                        eng, dsamp, R_cb, t_cb, q_meas_raw=q_cad, include_joints=include_joints, include_scale=False
                    )
                    if not include_joints:
                        Jd = Jd[:, :6]
                    Jd_n = Jd / 0.003
                    wd = self.depth_weight * self.scale2[c] * 0.25
                    Hc += wd * (Jd_n.T @ Jd_n)
            c0, c1 = 6 * c, 6 * c + 6
            H_mv[c0:c1, c0:c1] += Hc[:6, :6]
            if include_joints:
                H_mv[c0:c1, 6 * self.M :] += Hc[:6, 6:]
                H_mv[6 * self.M :, c0:c1] += Hc[6:, :6]
                H_mv[6 * self.M :, 6 * self.M :] += Hc[6:, 6:]
        return H_mv

    def candidate_H_map(
        self,
        T_bc_list: list[SE3Transform],
        candidate_pool: list[tuple[str, np.ndarray, str]],
        *,
        include_joints: bool = True,
    ) -> dict[str, np.ndarray]:
        need_recompute = (
            self._cache_T is None
            or self._cache_inc_joints != include_joints
            or any(Ta.delta_to(Tb)[0] > 4.0 or Ta.delta_to(Tb)[1] > 1.0 for Ta, Tb in zip(T_bc_list, self._cache_T))
        )
        if need_recompute:
            T_cb_list = [T.inverse() for T in T_bc_list]
            self._cache_cand = {
                name: self.pose_H(T_cb_list, q_cad, include_joints=include_joints)
                for name, q_cad, _ in candidate_pool
            }
            self._cache_T = [SE3Transform(T.R.copy(), T.t.copy()) for T in T_bc_list]
            self._cache_inc_joints = include_joints
        return self._cache_cand


def build_joint_to_group_map(hand_spec: HandModelSpec) -> tuple[list[int], tuple[str, ...]]:
    """Map every canonical joint index 0..N-1 to its finger group index (model-agnostic for any N-DoF hand)."""
    group_names = hand_spec.finger_group_names
    jname_to_group: dict[str, int] = {}
    for gi, (_, jnames) in enumerate(hand_spec.finger_groups):
        for jn in jnames:
            jname_to_group[jn] = gi
    mapping = [jname_to_group.get(jn, 0) for jn in hand_spec.canonical_joint_names]
    return mapping, group_names


def select_next_best_poses(
    hand_spec: HandModelSpec,
    fisher_bank: FastFisherBank,
    T_bc_list: list[SE3Transform],
    dq_cur_rad: np.ndarray,
    captured_train_q_raw: list[np.ndarray],
    candidate_pool: list[tuple[str, np.ndarray, str]],
    used_names: set[str],
    *,
    val_per_finger_list: list[dict[str, Any]] | None = None,
    train_per_finger_list: list[dict[str, Any]] | None = None,
    optimize_joints: bool = True,
    batch_size: int = 6,
    thumb_priority: float = 2.4,
    min_pose_sep_deg: float = 10.0,
    verbose: bool = True,
) -> list[tuple[str, np.ndarray, str, float]]:
    """Greedy adaptive A-optimal Next-Best-Pose batch selection for 1..M cameras and any N-DoF hand."""
    M = len(T_bc_list)
    dof = hand_spec.dof
    dim = (6 * M + dof) if optimize_joints else (6 * M)
    T_cb_list = [T.inverse() for T in T_bc_list]

    # 1. Accumulate current Fisher Information across all captured training poses
    H_cur = np.zeros((dim, dim), dtype=np.float64)
    captured_qs: list[np.ndarray] = []
    for q_raw in captured_train_q_raw:
        q_eff = np.asarray(q_raw, dtype=np.float64) + dq_cur_rad
        captured_qs.append(q_eff)
        H_cur += fisher_bank.pose_H(T_cb_list, q_eff, include_joints=optimize_joints)

    reg = np.zeros(dim, dtype=np.float64)
    for c in range(M):
        reg[6 * c : 6 * c + 3] = 1e4
        reg[6 * c + 3 : 6 * c + 6] = 1e3
    if optimize_joints:
        reg[6 * M :] = 1e2
    H_cur += np.diag(reg)

    # 2. Build adaptive parameter-variance target weight vector W_diag
    W_diag = np.zeros(dim, dtype=np.float64)
    rad2deg2 = (180.0 / math.pi) ** 2
    for c in range(M):
        W_diag[6 * c : 6 * c + 3] = 1e6 * (4.0 if not optimize_joints else 2.0)
        W_diag[6 * c + 3 : 6 * c + 6] = rad2deg2 * (30.0 if not optimize_joints else 25.0)

    if optimize_joints:
        j_to_grp, gnames = build_joint_to_group_map(hand_spec)
        n_grp = max(len(gnames), 1)
        grp_boost = np.ones(n_grp, dtype=np.float64)
        errs: list[float] = []
        for gname in gnames:
            ves = [float(vp.get(gname, {}).get("med_px", 1.0)) for vp in (val_per_finger_list or []) if vp]
            tes = [float(tp.get(gname, {}).get("med_px", 1.0)) for tp in (train_per_finger_list or []) if tp]
            ve = float(np.mean(ves)) if ves else 1.0
            te = float(np.mean(tes)) if tes else 1.0
            errs.append(0.6 * ve + 0.4 * te)
        mean_err = max(float(np.mean(errs)) if errs else 1.0, 0.5)
        for gi, e in enumerate(errs):
            grp_boost[gi] = max(0.7, (e / mean_err) ** 2)
            if "thumb" in gnames[gi].lower():
                grp_boost[gi] *= float(thumb_priority)

        # Joint-level identifiability boost: highlight under-excited distal joints (e.g. DIP)
        diag_q_info = np.maximum(np.diag(H_cur[6 * M :, 6 * M :]), 100.0)
        med_q_info = float(np.median(diag_q_info))
        joint_info_boost = np.clip(np.sqrt(med_q_info / diag_q_info), 0.85, 2.2)

        for j in range(dof):
            W_diag[6 * M + j] = rad2deg2 * grp_boost[j_to_grp[j]] * joint_info_boost[j]

        if verbose:
            print(
                f"  [active-NBV({M}cam)] group errors(px)={dict(zip(gnames, [round(e, 2) for e in errs]))} | "
                f"weights={dict(zip(gnames, [round(float(w), 2) for w in grp_boost]))}",
                flush=True,
            )

    sqrt_w = np.sqrt(np.maximum(W_diag, 0.0))

    # 3. Filter remaining candidate poses & fetch cached Fisher matrices
    cand_map = fisher_bank.candidate_H_map(T_bc_list, candidate_pool, include_joints=optimize_joints)
    avail: list[tuple[str, np.ndarray, str, np.ndarray]] = []
    for name, q_cad, cat in candidate_pool:
        if name in used_names:
            continue
        if any(float(np.rad2deg(np.max(np.abs(q_cad - cq)))) < min_pose_sep_deg for cq in captured_qs):
            continue
        avail.append((name, q_cad, cat, cand_map[name]))

    if not avail:
        return []

    # 4. Submodular greedy batch selection using Cholesky triangular solves
    chosen: list[tuple[str, np.ndarray, str, float]] = []
    H_work = H_cur.copy()
    chosen_qs: list[np.ndarray] = []
    base_tr = _weighted_inv_trace_cholesky(H_work, sqrt_w)
    remaining = list(range(len(avail)))

    for _ in range(min(batch_size, len(remaining))):
        best_idx = -1
        best_gain = -1.0
        for ri in remaining:
            name, q_cad, cat, H_c = avail[ri]
            if any(float(np.rad2deg(np.max(np.abs(q_cad - pq)))) < min_pose_sep_deg for pq in chosen_qs):
                continue
            gain = base_tr - _weighted_inv_trace_cholesky(H_work + H_c, sqrt_w)
            if gain > best_gain:
                best_gain = gain
                best_idx = ri
        if best_idx < 0:
            break
        name, q_cad, cat, H_c = avail[best_idx]
        H_work = H_work + H_c
        base_tr = _weighted_inv_trace_cholesky(H_work, sqrt_w)
        chosen.append((name, q_cad, cat, best_gain))
        chosen_qs.append(q_cad)
        remaining.remove(best_idx)

    return chosen


def _build_revo3_21dof_raw_candidates() -> list[tuple[str, list[float], str]]:
    """Enriched 21-DoF Revo3 candidate pool (5-DoF thumb decoupling + opposite-sign PIP/DIP + staircase)."""
    raw_cands: list[tuple[str, list[float], str]] = []
    f_flat_wide = [22, 5, 5, 5, 8, 5, 5, 5, -8, 5, 5, 5, -22, 5, 5, 5]
    f_flat_mid = [18, 12, 8, 5, 6, 12, 8, 5, -6, 12, 8, 5, -18, 12, 8, 5]
    f_gentle_curl = [20, 30, 20, 15, 6, 30, 20, 15, -6, 30, 20, 15, -20, 30, 20, 15]
    f_elev_wide = [22, 55, 15, 10, 8, 55, 15, 10, -8, 55, 15, 10, -22, 55, 15, 10]

    idx = 0
    for cmp_d, cmr_d, mcp_d, f_bg in [
        (15, 15, 15, f_flat_wide), (15, 55, 15, f_flat_wide), (35, 25, 20, f_flat_wide),
        (35, 75, 20, f_flat_wide), (55, 20, 20, f_flat_mid), (55, 65, 22, f_flat_wide),
        (55, 95, 18, f_flat_wide), (75, 25, 20, f_flat_wide), (75, 65, 20, f_flat_wide),
        (75, 95, 22, f_flat_wide), (95, 30, 18, f_flat_wide), (95, 70, 25, f_flat_mid),
        (102, 50, 20, f_flat_wide), (102, 90, 28, f_flat_mid),
    ]:
        for tag, pip_d, dip_d in [
            ("pipHi_dipNeg", 75, -5), ("pipNeg_dipHi", -5, 78),
            ("pipHi_dipHi", 72, 72), ("str_neg", -4, -4), ("pip40_dip75", 40, 75),
        ]:
            idx += 1
            raw_cands.append((f"cand_th_{idx:03d}_c{cmp_d}_r{cmr_d}_{tag}", [cmp_d, cmr_d, mcp_d, pip_d, dip_d] + f_bg, "thumb"))

    for cmp_d, cmr_d in [(25, 20), (45, 35), (65, 30), (65, 70), (85, 35), (85, 80), (98, 75)]:
        for mcp_d in (6, 32, 52, 65):
            for tag, pip_d, dip_d in [("str", 5, 5), ("pip60", 60, 5), ("dip65", 10, 65)]:
                idx += 1
                raw_cands.append((
                    f"cand_th_mcp_{idx:03d}_c{cmp_d}_r{cmr_d}_m{mcp_d}_{tag}",
                    [cmp_d, cmr_d, mcp_d, pip_d, dip_d] + f_flat_wide,
                    "thumb",
                ))

    for cmp_d, cmr_d, mcp_d, pip_d, dip_d in [
        (30, 40, 20, 65, -4), (60, 75, 25, -4, 72), (85, 45, 35, 50, 55),
        (45, 85, 20, 70, 50), (95, 85, 30, 20, 70), (25, 75, 15, 45, 65),
    ]:
        idx += 1
        raw_cands.append((f"cand_th_elev_{idx:03d}_c{cmp_d}_r{cmr_d}", [cmp_d, cmr_d, mcp_d, pip_d, dip_d] + f_elev_wide, "thumb_full"))
        idx += 1
        raw_cands.append((f"cand_th_curl_{idx:03d}_c{cmp_d}_r{cmr_d}", [cmp_d, cmr_d, mcp_d, pip_d, dip_d] + f_gentle_curl, "thumb_full"))

    raw_cands.extend([
        ("cand_4f_elev30_mpr_th",    [35, 25, 15, 15, 10,  25, 30, 10, 10,  15, 30, 10, 10,   5, 30, 10, 10,  -5, 30, 10, 10], "four_ext"),
        ("cand_4f_elev30_mpr_li",    [35, 25, 15, 15, 10,   5, 30, 10, 10,  -5, 30, 10, 10, -15, 30, 10, 10, -25, 30, 10, 10], "four_ext"),
        ("cand_4f_elev50_mpr_th",    [40, 30, 15, 20, 10,  24, 50, 15, 10,  14, 50, 15, 10,   4, 50, 15, 10,  -6, 50, 15, 10], "four_ext"),
        ("cand_4f_elev50_mpr_li",    [40, 30, 15, 20, 10,   6, 50, 15, 10,  -4, 50, 15, 10, -14, 50, 15, 10, -24, 50, 15, 10], "four_ext"),
        ("cand_4f_elev70_wide",      [45, 35, 15, 20, 15,  24, 70, 10, 10,   8, 70, 10, 10,  -8, 70, 10, 10, -24, 70, 10, 10], "four_ext"),
        ("cand_4f_elev80_str",       [50, 30, 12, 10,  5,  20, 80,  5,  5,   7, 80,  5,  5,  -7, 80,  5,  5, -20, 80,  5,  5], "four_ext"),
        ("cand_4f_pip78_dip_neg12",  [30, 25, 15, 50, -5,  18, 15, 78,-12,   6, 15, 78,-12,  -6, 15, 78,-12, -18, 15, 78,-12], "four_pipdip"),
        ("cand_4f_pip_neg4_dip75",   [30, 25, 15, -4, 72,  18, 30, -4, 75,   6, 30, -4, 75,  -6, 30, -4, 75, -18, 30, -4, 75], "four_pipdip"),
        ("cand_4f_mcp55_pip0_dip68", [40, 35, 15,  5, 65,  18, 55,  0, 68,   6, 55,  0, 68,  -6, 55,  0, 68, -18, 55,  0, 68], "four_pipdip"),
        ("cand_4f_mcp35_pip75_dip10",[35, 30, 15, 65, 10,  18, 35, 75, 10,   6, 35, 75, 10,  -6, 35, 75, 10, -18, 35, 75, 10], "four_pipdip"),
        ("cand_4f_mcp25_pip30_dip75",[35, 30, 15, 25, 70,  18, 25, 30, 75,   6, 25, 30, 75,  -6, 25, 30, 75, -18, 25, 30, 75], "four_pipdip"),
        ("cand_4f_diag_fwd_a",       [50, 45, 20, 55, 25,  18, 72, 25, 15,   6, 48, 45, 25,  -6, 26, 55, 45, -18,  8, 20, 68], "four_iso"),
        ("cand_4f_diag_rev_a",       [50, 45, 20, 20, 65,  18,  8, 20, 68,   6, 26, 55, 45,  -6, 48, 45, 25, -18, 72, 25, 15], "four_iso"),
        ("cand_4f_diag_fwd_b",       [70, 55, 25, 70, -4,  20, 75, 60, 10,   6, 50, 10, 70,  -6, 25, 65,-10, -20,  5, 10, 72], "four_iso"),
        ("cand_4f_diag_rev_b",       [70, 55, 25, -4, 72,  20,  5, 10, 72,   6, 25, 65,-10,  -6, 50, 10, 70, -20, 75, 60, 10], "four_iso"),
        ("cand_4f_ix_ri_high",       [35, 30, 15, 40, 30,  20, 75, 55, 40,   6,  6, 10, 10,  -6, 75, 55, 40, -20,  6, 10, 10], "four_iso"),
        ("cand_4f_mi_li_high",       [35, 30, 15, 40, 30,  20,  6, 10, 10,   6, 75, 55, 40,  -6,  6, 10, 10, -20, 75, 55, 40], "four_iso"),
        ("cand_4f_single_ix_up",     [30, 25, 15, 15, 15,  22, 75, 45, 60,   6,  6,  6,  6,  -6,  6,  6,  6, -20,  6,  6,  6], "four_iso"),
        ("cand_4f_single_mi_up",     [30, 25, 15, 15, 15,  22,  6,  6,  6,   6, 75, 45, 60,  -6,  6,  6,  6, -20,  6,  6,  6], "four_iso"),
        ("cand_4f_single_ri_up",     [30, 25, 15, 15, 15,  22,  6,  6,  6,   6,  6,  6,  6,  -6, 75, 45, 60, -20,  6,  6,  6], "four_iso"),
        ("cand_4f_single_li_up",     [30, 25, 15, 15, 15,  22,  6,  6,  6,   6,  6,  6,  6,  -6,  6,  6,  6, -20, 75, 45, 60], "four_iso"),
        ("cand_4f_mpr_scissor_a",    [40, 30, 15, 30, 20,  24, 65, 20, 55,   6, 12, 65, 10,  -6, 65, 20, 55, -24, 12, 65, 10], "four_iso"),
        ("cand_4f_mpr_scissor_b",    [40, 30, 15, 30, 20,  24, 12, 65, 10,   6, 65, 20, 55,  -6, 12, 65, 10, -24, 65, 20, 55], "four_iso"),
    ])
    return raw_cands


def build_safe_candidate_pool(
    hand_spec: HandModelSpec,
    checker: HandSafetyChecker | None = None,
    *,
    min_clearance_mm: float = 5.5,
    limit_margin_deg: float = 3.5,
    seed: int = 2026,
) -> list[tuple[str, np.ndarray, str]]:
    """Build a MuJoCo-safety-verified candidate pose pool for ANY N-DoF dexterous hand."""
    chk = checker or HandSafetyChecker(hand_spec)
    limits_rad = hand_spec.get_effective_limits_rad()
    lo_rad = limits_rad[:, 0] + np.deg2rad(limit_margin_deg)
    hi_rad = limits_rad[:, 1] - np.deg2rad(limit_margin_deg)
    open_q = (
        np.clip(hand_spec.open_pose_rad.copy(), lo_rad, hi_rad)
        if hand_spec.open_pose_rad is not None
        else 0.5 * (lo_rad + hi_rad)
    )

    raw_rad_cands: list[tuple[str, np.ndarray, str]] = []
    if hand_spec.dof == 21 and hand_spec.thumb_palm_guard_type == "revo3_right_sdf":
        for n, deg_l, cat in _build_revo3_21dof_raw_candidates():
            raw_rad_cands.append((n, np.deg2rad(np.asarray(deg_l, dtype=np.float64)), cat))
    else:
        # Procedural general N-DoF orthogonal + group-decoupled + Latin-Hypercube candidate generator
        rng = np.random.default_rng(seed)
        jname_to_idx = {jn: i for i, jn in enumerate(hand_spec.canonical_joint_names)}
        # 1. Per-joint individual low/mid/high excitations
        for j in range(hand_spec.dof):
            for frac, tag in ((0.12, "lo"), (0.55, "mid"), (0.88, "hi")):
                q = open_q.copy()
                q[j] = lo_rad[j] + frac * (hi_rad[j] - lo_rad[j])
                raw_rad_cands.append((f"cand_j{j:02d}_{tag}", q, "single_joint"))
        # 2. Per-finger-group opposite-sign & full-flexion decoupling poses
        for gname, jnames in hand_spec.finger_groups:
            g_idxs = [jname_to_idx[jn] for jn in jnames if jn in jname_to_idx]
            for pat_idx, fracs in enumerate([(0.82, 0.15), (0.15, 0.82), (0.75, 0.75), (0.40, 0.85)]):
                q = open_q.copy()
                for k_i, j_i in enumerate(g_idxs):
                    f_val = fracs[k_i % len(fracs)]
                    q[j_i] = lo_rad[j_i] + f_val * (hi_rad[j_i] - lo_rad[j_i])
                raw_rad_cands.append((f"cand_grp_{gname}_p{pat_idx}", q, f"group_{gname}"))
        # 3. Stratified multi-finger 3D parallax combinations
        for idx in range(48):
            u = rng.uniform(0.10, 0.88, size=hand_spec.dof)
            q = lo_rad + u * (hi_rad - lo_rad)
            raw_rad_cands.append((f"cand_lhs_{idx:03d}", q, "parallax_full"))

    safe_pool: list[tuple[str, np.ndarray, str]] = []
    for name, q_in, cat in raw_rad_cands:
        q_rad = np.clip(q_in.copy(), lo_rad, hi_rad)
        if hand_spec.thumb_palm_guard_type in ("revo3_right_sdf", "revo3_left_sdf"):
            q_probe = q_rad.copy()
            q_probe[2] = math.radians(80.0)
            cap_rad = float(chk.clamp_coupled_guards(q_probe)[0][2])
            if q_rad[2] > cap_rad - np.deg2rad(6.0):
                q_rad[2] = max(lo_rad[2], cap_rad - np.deg2rad(6.2))
        if np.any(q_rad < lo_rad - 1e-6) or np.any(q_rad > hi_rad + 1e-6):
            continue
        is_col, clr_mm, _ = chk.check_pose_collision(q_rad, min_finger_clearance_mm=min_clearance_mm)
        if is_col or clr_mm < min_clearance_mm:
            continue
        rep = chk.verify_sequence(
            [(name, q_rad)],
            min_finger_clearance_mm=max(2.0, min_clearance_mm - 0.5),
            limit_margin_deg=max(1.0, limit_margin_deg - 0.5),
        )
        if not rep.passed:
            continue
        if any(float(np.rad2deg(np.max(np.abs(q_rad - prev_q)))) < 7.5 for _, prev_q, _ in safe_pool):
            continue
        safe_pool.append((name, q_rad, cat))
    return safe_pool


def build_default_seed_and_val_poses(
    hand_spec: HandModelSpec,
    checker: HandSafetyChecker | None = None,
    *,
    num_seed: int = 10,
    num_val: int = 4,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    """Generate collision-safe orthogonal Round-0 seed poses and holdout validation poses for any N-DoF hand."""
    chk = checker or HandSafetyChecker(hand_spec)
    pool = build_safe_candidate_pool(
        hand_spec,
        chk,
        min_clearance_mm=5.0 if hand_spec.dof >= 16 else 2.5,
        limit_margin_deg=3.0,
    )
    if len(pool) < num_seed + num_val:
        raise RuntimeError(f"Safe candidate pool too small ({len(pool)}) for {num_seed} seed + {num_val} val poses.")

    # Farthest-point sampling in joint space guarantees maximally diverse orthogonal seed + holdout val sets
    chosen_idxs: list[int] = [0]
    qs = [p[1] for p in pool]
    total_pick = min(len(pool), num_seed + num_val)
    while len(chosen_idxs) < total_pick:
        best_i = -1
        best_min_d = -1.0
        for idx, q in enumerate(qs):
            if idx in chosen_idxs:
                continue
            min_d = min(float(np.linalg.norm(q - qs[c])) for c in chosen_idxs)
            if min_d > best_min_d:
                best_min_d = min_d
                best_i = idx
        if best_i < 0:
            break
        chosen_idxs.append(best_i)

    val_poses = [(f"val_{k:02d}_{pool[i][0]}", pool[i][1]) for k, i in enumerate(chosen_idxs[:num_val])]
    seed_poses = [(f"seed_{k:02d}_{pool[i][0]}", pool[i][1]) for k, i in enumerate(chosen_idxs[num_val:total_pick])]
    return seed_poses, val_poses


def order_poses_min_travel(
    poses: list[tuple[str, np.ndarray]],
    start_q: np.ndarray,
    checker: HandSafetyChecker,
    *,
    min_clearance_mm: float = 5.0,
) -> list[tuple[str, np.ndarray]]:
    """Nearest-neighbor collision-aware pose ordering within a batch to minimize joint travel & detours."""
    if len(poses) <= 2:
        return list(poses)
    rem = list(range(len(poses)))
    ordered: list[tuple[str, np.ndarray]] = []
    cur_q = start_q.copy()
    while rem:
        best_i = rem[0]
        best_cost = 1e9
        for idx in rem:
            name_i, q_i = poses[idx]
            step_deg = float(np.rad2deg(np.max(np.abs(q_i - cur_q))))
            rep = checker.verify_sequence([("cur", cur_q), (name_i, q_i)], min_finger_clearance_mm=min_clearance_mm)
            cost = step_deg + (0.0 if rep.passed else 75.0)
            if cost < best_cost:
                best_cost = cost
                best_i = idx
        ordered.append(poses[best_i])
        cur_q = poses[best_i][1].copy()
        rem.remove(best_i)
    return ordered


def capture_hardware_pose_batch(
    hand: Any,
    cameras: list[tuple[str, Any]],
    checker: HandSafetyChecker,
    hand_spec: HandModelSpec,
    poses: list[tuple[str, np.ndarray]],
    *,
    split: str,
    dq_cur_rad: np.ndarray,
    move_s: float = 0.95,
    settle_s: float = 0.22,
    avg_frames: int = 5,
    last_q_cad: np.ndarray | None = None,
    min_clearance_mm: float = 5.0,
    optimize_order: bool = True,
) -> tuple[list[list[PoseObservation]], np.ndarray]:
    """Safely step a real hand through a pose batch, sampling encoders + all M cameras concurrently."""
    open_pose = (
        hand_spec.open_pose_rad.copy()
        if hand_spec.open_pose_rad is not None
        else np.zeros(hand_spec.dof, dtype=np.float64)
    )
    obs_by_cam: list[list[PoseObservation]] = [[] for _ in cameras]
    prev_q = open_pose if last_q_cad is None else last_q_cad.copy()
    exec_poses = (
        order_poses_min_travel(poses, prev_q, checker, min_clearance_mm=min_clearance_mm)
        if (optimize_order and len(poses) > 2)
        else list(poses)
    )

    with ThreadPoolExecutor(max_workers=1 + len(cameras)) as pool:
        for idx, (name, q_cad) in enumerate(exec_poses):
            rep = checker.verify_sequence([("prev", prev_q), (name, q_cad)], min_finger_clearance_mm=min_clearance_mm)
            if not rep.passed:
                hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_cur_rad, duration_s=0.75)
                time.sleep(0.08)
                prev_q = open_pose.copy()

            step_deg = float(np.rad2deg(np.max(np.abs(q_cad - prev_q))))
            dur_s = float(np.clip(0.38 + (step_deg / 85.0) * max(move_s - 0.38, 0.05), min(0.42, move_s), move_s))
            hand.smoothstep_to_cad(q_cad, dq_0_rad=dq_cur_rad, duration_s=dur_s)
            if settle_s > 0.0:
                time.sleep(min(settle_s, 0.14))
            hand.wait_until_settled(timeout_s=max(0.16, settle_s), vel_thresh_rad_s=0.04)

            fut_q = pool.submit(hand.sample_averaged_raw_qpos, num_samples=8, interval_s=0.012)
            futs_cam = [pool.submit(cam.capture_averaged, num_frames=avg_frames, flush_frames=1) for _, cam in cameras]
            q_meas, q_std, max_curr = fut_q.result()
            meta = {"q_std_deg": round(q_std, 4), "max_curr_a": round(max_curr, 4)}

            for ci, fut_c in enumerate(futs_cam):
                obs_by_cam[ci].append(
                    PoseObservation(
                        name=name,
                        split=split,
                        frame=fut_c.result(),
                        q_meas_raw_rad=q_meas.copy(),
                        q_cmd_cad_rad=q_cad.copy(),
                        meta=dict(meta),
                    )
                )
            prev_q = q_cad.copy()

    hand.smoothstep_to_cad(open_pose, dq_0_rad=dq_cur_rad, duration_s=0.75)
    time.sleep(0.08)
    return obs_by_cam, open_pose


def render_convergence_plot(history: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Render a 2x2 closed-loop active calibration convergence dashboard PNG using OpenCV (no matplotlib)."""
    dst = Path(out_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1400, 820
    canvas = np.full((H, W, 3), 24, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Closed-Loop Active Hand-Eye & Joint-Zero Calibration Convergence",
        (30, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.88,
        (240, 245, 250),
        2,
        cv2.LINE_AA,
    )
    if not history:
        cv2.imwrite(str(dst), canvas)
        return dst

    x_labels = [f"R{h['round']} ({h['num_train_poses']})" for h in history]
    panels = [
        (
            "1. Holdout Val & Train Error (px, median)",
            (30, 70, 675, 420),
            [
                ("Val Finger", [h.get("val_fing_med_px", 0.0) for h in history], (60, 220, 255)),
                ("Train Fing", [h.get("train_fing_med_px", 0.0) for h in history], (100, 240, 130)),
                ("Val Palm", [h.get("val_palm_med_px", 0.0) for h in history], (200, 200, 200)),
            ],
        ),
        (
            "2. Joint-Zero Uncertainty std (deg)",
            (715, 70, 1370, 420),
            [
                ("Max dq0 std", [h.get("max_dq_std_deg", 0.0) for h in history], (80, 140, 255)),
                ("Mean dq0 std", [h.get("mean_dq_std_deg", 0.0) for h in history], (100, 240, 130)),
            ],
        ),
        (
            "3. Online Estimate Drift vs Previous Round",
            (30, 455, 675, 795),
            [
                ("max |ddq0| (deg)", [h.get("step_max_ddq_deg", 0.0) for h in history], (70, 170, 255)),
                ("|d_ext_pos| (mm)", [h.get("step_dext_mm", 0.0) for h in history], (255, 160, 220)),
            ],
        ),
        (
            "4. Observability cond(H_q_schur)/100 & cond(H_ext)/10",
            (715, 455, 1370, 795),
            [
                ("cond(H_q)/100", [h.get("cond_q_schur", 0.0) / 100.0 for h in history], (255, 190, 80)),
                ("cond(H_ext)/10", [h.get("cond_ext", 0.0) / 10.0 for h in history], (60, 220, 255)),
            ],
        ),
    ]

    for title, (x0, y0, x1, y1), series in panels:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (36, 40, 52), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 78, 96), 1)
        cv2.putText(canvas, title, (x0 + 14, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 248), 1, cv2.LINE_AA)
        px0, py0, px1, py1 = x0 + 62, y0 + 58, x1 - 24, y1 - 48
        cv2.rectangle(canvas, (px0, py0), (px1, py1), (26, 30, 40), -1)

        all_vals = [float(v) for _, ys, _ in series for v in ys if np.isfinite(v)]
        ymax = max(max(all_vals) * 1.15 if all_vals else 1.0, 0.25)
        for gi in range(5):
            frac = gi / 4.0
            gy = int(round(py1 - frac * (py1 - py0)))
            cv2.line(canvas, (px0, gy), (px1, gy), (52, 58, 74), 1)
            cv2.putText(canvas, f"{frac * ymax:.2f}", (x0 + 8, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 190), 1, cv2.LINE_AA)

        n_pts = len(history)
        xs = [int(round(px0 + (px1 - px0) * (i / max(n_pts - 1, 1)))) for i in range(n_pts)]
        for i, xl in enumerate(x_labels):
            cv2.line(canvas, (xs[i], py0), (xs[i], py1), (45, 50, 65), 1)
            cv2.putText(canvas, xl, (xs[i] - 24, py1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 200, 215), 1, cv2.LINE_AA)

        lx = x0 + 16
        for label, ys, col in series:
            cv2.line(canvas, (lx, y0 + 42), (lx + 16, y0 + 42), col, 2)
            cv2.putText(canvas, label, (lx + 22, y0 + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            lx += 165
            pts = [
                (xs[i], int(round(py1 - np.clip(float(v) / ymax, 0.0, 1.0) * (py1 - py0))))
                for i, v in enumerate(ys)
                if np.isfinite(v)
            ]
            for i in range(len(pts) - 1):
                cv2.line(canvas, pts[i], pts[i + 1], col, 2, cv2.LINE_AA)
            for i, p in enumerate(pts):
                cv2.circle(canvas, p, 4, col, -1, cv2.LINE_AA)
                if i == len(pts) - 1:
                    cv2.putText(canvas, f"{ys[i]:.2f}", (p[0] - 22, max(py0 + 14, p[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    cv2.imwrite(str(dst), canvas)
    return dst


def run_simulated_closed_loop(
    hand_spec: HandModelSpec,
    sim_rigs: list[SimulatedCalibrationRig],
    *,
    T_bc_inits: list[SE3Transform],
    dq_0_init_rad: np.ndarray | None = None,
    camera_ids: list[str] | None = None,
    include_depth: list[bool] | None = None,
    num_seed: int = 8,
    num_val: int = 3,
    cl_config: ClosedLoopConfig | None = None,
) -> tuple[MultiViewCalibrationResult, list[dict[str, Any]], list[list[PoseObservation]]]:
    """Run hardware-free closed-loop A-optimal Next-Best-Pose calibration across 1..M simulated cameras."""
    cfg = cl_config or ClosedLoopConfig()
    M = len(sim_rigs)
    cam_ids = camera_ids or [f"sim_cam_{i}" for i in range(M)]
    inc_dep = include_depth if include_depth is not None else [True] * M
    checker = HandSafetyChecker(hand_spec)

    cand_pool = build_safe_candidate_pool(
        hand_spec,
        checker,
        min_clearance_mm=5.0 if hand_spec.dof >= 16 else 2.5,
        limit_margin_deg=3.0,
    )
    seed_poses, val_poses = build_default_seed_and_val_poses(
        hand_spec, checker, num_seed=num_seed, num_val=num_val
    )
    used_names: set[str] = {n.split("_", 2)[-1] for n, _ in (seed_poses + val_poses)}

    def _sim_capture(poses_in: list[tuple[str, np.ndarray]], split: str, dq_est: np.ndarray) -> list[list[PoseObservation]]:
        # Command q_cmd_raw = q_des_cad - dq_est => physical true pose is q_true = q_cmd_raw + dq_gt
        out_c: list[list[PoseObservation]] = []
        for ci, rig in enumerate(sim_rigs):
            cal_poses = [
                CalibrationPose(name=nm, q_cad_rad=(q_des - dq_est + rig.dq_0_gt_rad), split=split)
                for nm, q_des in poses_in
            ]
            obs_l = rig.generate_dataset(cal_poses, include_depth=inc_dep[ci])
            for o, (_, q_des) in zip(obs_l, poses_in):
                o.q_cmd_cad_rad = q_des.copy()
            out_c.append(obs_l)
        return out_c

    dq_cur = (
        np.zeros(hand_spec.dof, dtype=np.float64)
        if dq_0_init_rad is None
        else np.asarray(dq_0_init_rad, dtype=np.float64).reshape(hand_spec.dof).copy()
    )
    dq_ref = dq_cur.copy()
    T_cur_list = list(T_bc_inits)

    val_by_cam = _sim_capture(val_poses, "val", dq_cur)
    train_by_cam = _sim_capture(seed_poses, "train", dq_cur)

    intrs = [rig.intrinsics for rig in sim_rigs]
    history: list[dict[str, Any]] = []

    with (
        MultiViewCalibrationSolver(hand_spec, intrs, camera_ids=cam_ids) as mv_solver,
        FastFisherBank(hand_spec, intrs, inc_dep, depth_weight=cfg.depth_weight) as fisher_bank,
    ):
        online_cfg = SolverConfig.for_intrinsics(
            float(np.mean([intr.fx for intr in intrs])),
            fast_online=True,
            use_depth=any(inc_dep),
            depth_weight=cfg.depth_weight,
            run_ablations=False,
            verbose=False,
        )

        for rnd in range(0, cfg.max_rounds + 1):
            if rnd > 0:
                va_pf = [(r.val_after or r.train_after).get("per_finger", {}) for r in mv_res.per_camera_results]
                tr_pf = [r.train_after.get("per_finger", {}) for r in mv_res.per_camera_results]
                selected = select_next_best_poses(
                    hand_spec,
                    fisher_bank,
                    T_cur_list,
                    dq_cur,
                    [o.q_meas_raw_rad for o in train_by_cam[0]],
                    cand_pool,
                    used_names,
                    val_per_finger_list=va_pf,
                    train_per_finger_list=tr_pf,
                    optimize_joints=cfg.optimize_joints,
                    batch_size=cfg.batch_size,
                    thumb_priority=cfg.thumb_priority,
                    min_pose_sep_deg=cfg.min_pose_sep_deg,
                    verbose=cfg.verbose,
                )
                if not selected:
                    break
                new_batch = _sim_capture([(n, q) for n, q, _, _ in selected], "train", dq_cur)
                for ci in range(M):
                    train_by_cam[ci].extend(new_batch[ci])
                for n, _, _, _ in selected:
                    used_names.add(n)

            t0 = time.perf_counter()
            T_prev = list(T_cur_list)
            dq_prev = dq_cur.copy()
            obs_cur = [
                downsample_observations_2x(tr + va)
                for tr, va in zip(train_by_cam, val_by_cam)
            ]
            mv_res = mv_solver.solve(
                obs_cur,
                T_base_camera_inits=T_cur_list,
                dq_0_init_rad=dq_cur,
                config=online_cfg,
            )
            T_cur_list = [r.T_base_camera for r in mv_res.per_camera_results]
            dq_cur = mv_res.dq_0_rad.copy()

            dpos_mm = max(Ta.delta_to(Tb)[0] for Ta, Tb in zip(T_cur_list, T_prev))
            drot_deg = max(Ta.delta_to(Tb)[1] for Ta, Tb in zip(T_cur_list, T_prev))
            ddq_deg = np.rad2deg(np.abs(dq_cur - dq_prev))
            va_l = [r.val_after or r.train_after for r in mv_res.per_camera_results]
            tr_l = [r.train_after for r in mv_res.per_camera_results]
            h_entry = {
                "round": rnd,
                "num_train_poses": len(train_by_cam[0]),
                "num_val_poses": len(val_by_cam[0]),
                "solve_s": round(time.perf_counter() - t0, 3),
                "train_palm_med_px": float(np.mean([t["palm_med_px"] for t in tr_l])),
                "train_fing_med_px": float(np.mean([t["fing_med_px"] for t in tr_l])),
                "val_palm_med_px": float(np.mean([v["palm_med_px"] for v in va_l])),
                "val_fing_med_px": float(np.mean([v["fing_med_px"] for v in va_l])),
                "cond_ext": float(max(r.observability.full_ext_condition_number for r in mv_res.per_camera_results)),
                "cond_q_schur": float(mv_res.joint_schur_condition_number),
                "max_dq_std_deg": float(np.max(mv_res.dq_0_std_deg)),
                "mean_dq_std_deg": float(np.mean(mv_res.dq_0_std_deg)),
                "step_dext_mm": round(float(dpos_mm), 3),
                "step_dext_deg": round(float(drot_deg), 4),
                "step_max_ddq_deg": round(float(np.max(ddq_deg)), 3),
                "step_mean_ddq_deg": round(float(np.mean(ddq_deg)), 3),
            }
            history.append(h_entry)
            if (
                rnd >= cfg.min_rounds
                and h_entry["step_max_ddq_deg"] <= cfg.stop_ddq_deg
                and h_entry["step_dext_mm"] <= cfg.stop_dext_mm
                and h_entry["max_dq_std_deg"] <= cfg.stop_max_std_deg
            ):
                break

        # Final full-resolution 3-stage polish
        all_obs_by_cam = [tr + va for tr, va in zip(train_by_cam, val_by_cam)]
        final_cfg = SolverConfig.for_intrinsics(
            float(np.mean([intr.fx for intr in intrs])),
            fast_online=False,
            use_depth=any(inc_dep),
            depth_weight=cfg.depth_weight,
            run_ablations=False,
            verbose=cfg.verbose,
        )
        final_res = mv_solver.solve(
            all_obs_by_cam,
            T_base_camera_inits=T_cur_list,
            dq_0_init_rad=dq_cur,
            config=final_cfg,
            T_base_camera_before_eval=T_bc_inits,
            dq_0_before_eval_rad=dq_ref,
        )
    return final_res, history, all_obs_by_cam
