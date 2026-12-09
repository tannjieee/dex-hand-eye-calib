"""Hessian block conditioning, Schur-complement identifiability, and uncertainty analysis."""
from __future__ import annotations

import math

import numpy as np

from dex_hand_eye_calib.core.types import CalibrationMode, ObservabilityReport


def _condition_number(H: np.ndarray, scales: np.ndarray | None = None) -> tuple[float, list[float]]:
    """Compute dimensionless condition number and singular values of a symmetric PSD block."""
    if H.size == 0:
        return 0.0, []
    if scales is not None:
        S = np.asarray(scales, dtype=np.float64)
        Hs = (H * S[:, None]) * S[None, :]
    else:
        Hs = H
    eigvals = np.linalg.eigvalsh(0.5 * (Hs + Hs.T))
    eigvals = np.maximum(eigvals, 0.0)
    sv = eigvals[::-1]
    if sv[0] <= 1e-12:
        return float("inf"), [float(v) for v in sv]
    if sv[-1] <= 1e-12:
        return float("inf"), [float(v) for v in sv]
    return float(sv[0] / sv[-1]), [float(v) for v in sv]


def analyze_observability(
    JTJ_total: np.ndarray,
    JTJ_palm: np.ndarray,
    Lambda_prior: np.ndarray,
    *,
    sigma_px_mad: float,
    contour_stride: int,
    corr_length_px: float,
    joint_names: tuple[str, ...],
    mode: CalibrationMode,
    min_joint_fisher_info: float = 50.0,
    char_lever_arm_m: float = 0.08,
) -> ObservabilityReport:
    """Compute palm-anchor conditioning, Schur-complement joint identifiability, and posterior stds.

    The 6+N normal matrix is partitioned as:
      H = [[H_ee, H_eq],
           [H_qe, H_qq]]
    where H_ee = H_ee_palm + H_ee_finger.
    """
    dof = len(joint_names)
    # Dimensionless scaling for 6-DoF extrinsics: multiply translation columns by char_lever_arm_m
    # so translation (in units of lever arm) and rotation (rad) have commensurate Fisher units.
    ext_scales = np.array([char_lever_arm_m, char_lever_arm_m, char_lever_arm_m, 1.0, 1.0, 1.0], dtype=np.float64)

    H_ee = JTJ_total[:6, :6]
    H_ee_palm = JTJ_palm[:6, :6]
    H_eq = JTJ_total[:6, 6 : 6 + dof]
    H_qq = JTJ_total[6 : 6 + dof, 6 : 6 + dof]

    Lam_e = Lambda_prior[:6, :6]
    Lam_q = Lambda_prior[6 : 6 + dof, 6 : 6 + dof]

    palm_cond, palm_sv = _condition_number(H_ee_palm, ext_scales)
    full_ext_cond, _ = _condition_number(H_ee, ext_scales)

    # Effective independent sample inflation factor along correlated pixel contours
    corr_factor = math.sqrt(max(1.0, float(corr_length_px) / max(1.0, float(contour_stride)) * 2.0))
    sigma_eff = max(float(sigma_px_mad), 0.5) * corr_factor

    # Posterior covariance depending on active mode
    if mode == CalibrationMode.EXTRINSICS_ONLY:
        H_e_reg = H_ee + Lam_e + np.eye(6) * 1e-9
        cov_e = np.linalg.inv(H_e_reg)
        ext_std_pos_mm = (np.sqrt(np.maximum(np.diag(cov_e)[:3], 0.0)) * sigma_eff * 1000.0).tolist()
        ext_std_rot_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_e)[3:6], 0.0)) * sigma_eff).tolist()
        return ObservabilityReport(
            palm_ext_condition_number=palm_cond,
            palm_ext_singular_values=palm_sv,
            full_ext_condition_number=full_ext_cond,
            joint_schur_condition_number=0.0,
            joint_effective_info=[0.0] * dof,
            joint_ext_coupling_ratio=[0.0] * dof,
            dq_0_std_deg=[0.0] * dof,
            ext_std_pos_mm=ext_std_pos_mm,
            ext_std_rot_deg=ext_std_rot_deg,
            under_observed_joints=[],
            sigma_px_mad=float(sigma_px_mad),
            corr_inflation_factor=corr_factor,
        )

    if mode == CalibrationMode.ZEROS_ONLY:
        H_schur_q = H_qq.copy()
        ext_std_pos_mm = [0.0, 0.0, 0.0]
        ext_std_rot_deg = [0.0, 0.0, 0.0]
        coupling_ratio = np.zeros(dof, dtype=np.float64)
        cov_q = np.linalg.inv(H_qq + Lam_q + np.eye(dof) * 1e-9)
    else:
        # JOINT_FULL: Schur complement of H_qq eliminating extrinsics uncertainty
        H_ee_reg = H_ee + Lam_e + np.eye(6) * 1e-9
        H_schur_q = H_qq - H_eq.T @ np.linalg.solve(H_ee_reg, H_eq)
        H_schur_q = 0.5 * (H_schur_q + H_schur_q.T)

        diag_raw = np.maximum(np.diag(H_qq), 1e-9)
        diag_schur = np.maximum(np.diag(H_schur_q), 0.0)
        coupling_ratio = np.clip(1.0 - diag_schur / diag_raw, 0.0, 1.0)

        H_full_reg = JTJ_total[: 6 + dof, : 6 + dof] + Lambda_prior[: 6 + dof, : 6 + dof] + np.eye(6 + dof) * 1e-9
        cov_full = np.linalg.inv(H_full_reg)
        cov_e = cov_full[:6, :6]
        cov_q = cov_full[6 : 6 + dof, 6 : 6 + dof]
        ext_std_pos_mm = (np.sqrt(np.maximum(np.diag(cov_e)[:3], 0.0)) * sigma_eff * 1000.0).tolist()
        ext_std_rot_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_e)[3:6], 0.0)) * sigma_eff).tolist()

    joint_schur_cond, _ = _condition_number(H_schur_q)
    eff_info = np.maximum(np.diag(H_schur_q), 0.0)
    dq_std_rad = np.sqrt(np.maximum(np.diag(cov_q), 0.0)) * sigma_eff
    dq_std_deg = np.rad2deg(dq_std_rad).tolist()

    under_obs = [
        joint_names[j]
        for j in range(dof)
        if float(eff_info[j]) < float(min_joint_fisher_info)
    ]

    return ObservabilityReport(
        palm_ext_condition_number=palm_cond,
        palm_ext_singular_values=palm_sv,
        full_ext_condition_number=full_ext_cond,
        joint_schur_condition_number=joint_schur_cond,
        joint_effective_info=[float(v) for v in eff_info],
        joint_ext_coupling_ratio=[float(v) for v in coupling_ratio],
        dq_0_std_deg=dq_std_deg,
        ext_std_pos_mm=ext_std_pos_mm,
        ext_std_rot_deg=ext_std_rot_deg,
        under_observed_joints=under_obs,
        sigma_px_mad=float(sigma_px_mad),
        corr_inflation_factor=corr_factor,
    )


def analyze_multiview_observability(
    JTJ_mv: np.ndarray,
    JTJ_palm_by_cam: list[np.ndarray],
    Lambda_prior_mv: np.ndarray,
    *,
    num_cameras: int,
    sigma_px_mad: float,
    contour_stride: int,
    corr_length_px: float,
    joint_names: tuple[str, ...],
    min_joint_fisher_info: float = 50.0,
    char_lever_arm_m: float = 0.08,
) -> tuple[list[ObservabilityReport], float, np.ndarray]:
    """Exact block-Schur observability and posterior uncertainty for M-camera (6M + N)-DoF bundle adjustment.

    Exploits the block-diagonal structure of camera extrinsics H_ee = diag(H_e1, ..., H_eM):
      S_q = H_qq + Lam_q - sum_{c=1}^M H_{e_c, q}^T (H_{e_c, e_c} + Lam_{e_c})^{-1} H_{e_c, q}
    avoiding O((6M + N)^3) dense inversion and computing exact multi-view triangulated joint uncertainties.
    """
    M = int(num_cameras)
    dof = len(joint_names)
    ext_scales = np.array([char_lever_arm_m, char_lever_arm_m, char_lever_arm_m, 1.0, 1.0, 1.0], dtype=np.float64)
    corr_factor = math.sqrt(max(1.0, float(corr_length_px) / max(1.0, float(contour_stride)) * 2.0))
    sigma_eff = max(float(sigma_px_mad), 0.35) * corr_factor

    H_qq_raw = JTJ_mv[6 * M : 6 * M + dof, 6 * M : 6 * M + dof]
    Lam_q = Lambda_prior_mv[6 * M : 6 * M + dof, 6 * M : 6 * M + dof]

    # Exact block-wise Schur complement eliminating all M 6-DoF camera blocks in O(M * 6^3 + M * 6 * N^2)
    H_schur_data = H_qq_raw.copy()
    H_ee_inv_Heq: list[np.ndarray] = []
    H_ee_regs: list[np.ndarray] = []
    for c in range(M):
        c0, c1 = 6 * c, 6 * c + 6
        H_ec = JTJ_mv[c0:c1, c0:c1] + Lambda_prior_mv[c0:c1, c0:c1] + np.eye(6) * 1e-9
        H_ec_q = JTJ_mv[c0:c1, 6 * M : 6 * M + dof]
        solved = np.linalg.solve(H_ec, H_ec_q)
        H_schur_data -= H_ec_q.T @ solved
        H_ee_inv_Heq.append(solved)
        H_ee_regs.append(H_ec)

    H_schur_data = 0.5 * (H_schur_data + H_schur_data.T)
    joint_schur_cond, _ = _condition_number(H_schur_data)
    eff_info = np.maximum(np.diag(H_schur_data), 0.0)
    diag_raw = np.maximum(np.diag(H_qq_raw), 1e-9)
    coupling_ratio = np.clip(1.0 - eff_info / diag_raw, 0.0, 1.0)

    cov_q_unit = np.linalg.inv(H_schur_data + Lam_q + np.eye(dof) * 1e-9)
    dq_std_deg_arr = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_q_unit), 0.0)) * sigma_eff)
    under_obs = [joint_names[j] for j in range(dof) if float(eff_info[j]) < float(min_joint_fisher_info)]

    reports: list[ObservabilityReport] = []
    for c in range(M):
        c0, c1 = 6 * c, 6 * c + 6
        H_ec_raw = JTJ_mv[c0:c1, c0:c1]
        palm_cond, palm_sv = _condition_number(JTJ_palm_by_cam[c][:6, :6], ext_scales)
        full_ext_cond, _ = _condition_number(H_ec_raw, ext_scales)
        # Exact marginal extrinsics covariance via block matrix inversion lemma:
        # Cov(e_c) = H_ec^-1 + (H_ec^-1 H_{ec,q}) Cov(q) (H_ec^-1 H_{ec,q})^T
        A_c = H_ee_inv_Heq[c]
        cov_ec_unit = np.linalg.inv(H_ee_regs[c]) + A_c @ cov_q_unit @ A_c.T
        ext_std_pos_mm = (np.sqrt(np.maximum(np.diag(cov_ec_unit)[:3], 0.0)) * sigma_eff * 1000.0).tolist()
        ext_std_rot_deg = np.rad2deg(np.sqrt(np.maximum(np.diag(cov_ec_unit)[3:6], 0.0)) * sigma_eff).tolist()
        reports.append(
            ObservabilityReport(
                palm_ext_condition_number=palm_cond,
                palm_ext_singular_values=palm_sv,
                full_ext_condition_number=full_ext_cond,
                joint_schur_condition_number=joint_schur_cond,
                joint_effective_info=[float(v) for v in eff_info],
                joint_ext_coupling_ratio=[float(v) for v in coupling_ratio],
                dq_0_std_deg=dq_std_deg_arr.tolist(),
                ext_std_pos_mm=ext_std_pos_mm,
                ext_std_rot_deg=ext_std_rot_deg,
                under_observed_joints=list(under_obs),
                sigma_px_mad=float(sigma_px_mad),
                corr_inflation_factor=corr_factor,
            )
        )
    return reports, joint_schur_cond, dq_std_deg_arr
