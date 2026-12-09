"""Analytical and finite-difference Jacobians on SE(3) x R^N (and optional joint scale)."""
from __future__ import annotations

import mujoco
import numpy as np

from dex_hand_eye_calib.core.pinhole import perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine


def compute_normal_jacobian(
    engine: MuJoCoContourEngine,
    samples: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    R_cb: np.ndarray,
    t_cb: np.ndarray,
    *,
    q_meas_raw: np.ndarray | None = None,
    include_joints: bool = True,
    include_scale: bool = False,
) -> np.ndarray:
    """Analytical Jacobian of 1D normal projection d(n^T pi(P_c)) / d[ext(6), dq(N), dscale(N)].

    Assumes `engine.d` has already had `mj_forward` evaluated at the current `q_cad`!
    """
    dof = engine.hand_spec.dof
    ncols = 6 + (dof if include_joints else 0) + (dof if (include_joints and include_scale) else 0)

    u = samples["u"][valid_mask]
    v = samples["v"][valid_mask]
    nx = samples["nx"][valid_mask]
    ny = samples["ny"][valid_mask]
    z = samples["z"][valid_mask]
    gids = samples["gid"][valid_mask]
    n_pts = u.size

    J = np.zeros((n_pts, ncols), dtype=np.float64)
    if n_pts == 0:
        return J

    xc = (u - engine.cx) * z / engine.fx
    yc = (v - engine.cy) * z / engine.fy
    Pc = np.stack([xc, yc, z], axis=1)
    Pb = (Pc - t_cb[None, :]) @ R_cb

    invz = 1.0 / z
    invz2 = invz * invz
    du_dPc = np.stack([engine.fx * invz, np.zeros_like(z), -engine.fx * xc * invz2], axis=1)
    dv_dPc = np.stack([np.zeros_like(z), engine.fy * invz, -engine.fy * yc * invz2], axis=1)
    dn_dPc = nx[:, None] * du_dPc + ny[:, None] * dv_dPc
    dn_dPb = dn_dPc @ R_cb

    pivot_b = engine.hand_spec.palm_pivot_base_m
    J[:, 0:3] = dn_dPc
    J[:, 3:6] = np.cross(Pb - pivot_b[None, :], dn_dPb)

    if not include_joints:
        return J

    bids = engine.m.geom_bodyid[gids]
    jacp = np.zeros((3, engine.m.nv), dtype=np.float64)
    jacr = np.zeros((3, engine.m.nv), dtype=np.float64)
    dof_adrs = engine.dof_adrs

    for bid in np.unique(bids):
        idx_b = np.where(bids == bid)[0]
        p_org = engine.d.xpos[int(bid)]
        mujoco.mj_jac(engine.m, engine.d, jacp, jacr, p_org, int(bid))
        jp_c = jacp[:, dof_adrs]  # (3, dof)
        jr_c = jacr[:, dof_adrs]  # (3, dof)
        dp = Pb[idx_b] - p_org[None, :]
        g_b = dn_dPb[idx_b]
        J_q = g_b @ jp_c + np.cross(dp, g_b) @ jr_c
        J[idx_b, 6 : 6 + dof] = J_q
        if include_scale and q_meas_raw is not None:
            J[idx_b, 6 + dof : 6 + 2 * dof] = J_q * q_meas_raw[None, :]
    return J


def compute_depth_jacobian(
    engine: MuJoCoContourEngine,
    depth_samples: dict[str, np.ndarray],
    R_cb: np.ndarray,
    t_cb: np.ndarray,
    *,
    q_meas_raw: np.ndarray | None = None,
    include_joints: bool = True,
    include_scale: bool = False,
) -> np.ndarray:
    """Analytical Jacobian of camera depth Z_c w.r.t. [ext(6), dq(N), dscale(N)] in meters."""
    dof = engine.hand_spec.dof
    ncols = 6 + (dof if include_joints else 0) + (dof if (include_joints and include_scale) else 0)

    u = depth_samples["u"]
    v = depth_samples["v"]
    z = depth_samples["z"]
    gids = depth_samples["gid"]
    n_pts = u.size

    J = np.zeros((n_pts, ncols), dtype=np.float64)
    if n_pts == 0:
        return J

    xc = (u - engine.cx) * z / engine.fx
    yc = (v - engine.cy) * z / engine.fy
    Pc = np.stack([xc, yc, z], axis=1)
    Pb = (Pc - t_cb[None, :]) @ R_cb

    # Optical axis +Z_c expressed in hand base frame: r3 = R_cb^T e_3 = third row of R_cb
    r3 = R_cb[2, :]  # (3,)
    pivot_b = engine.hand_spec.palm_pivot_base_m
    J[:, 2] = 1.0
    J[:, 3:6] = np.cross(Pb - pivot_b[None, :], r3[None, :])

    if not include_joints:
        return J

    bids = engine.m.geom_bodyid[gids]
    jacp = np.zeros((3, engine.m.nv), dtype=np.float64)
    jacr = np.zeros((3, engine.m.nv), dtype=np.float64)
    dof_adrs = engine.dof_adrs

    for bid in np.unique(bids):
        idx_b = np.where(bids == bid)[0]
        p_org = engine.d.xpos[int(bid)]
        mujoco.mj_jac(engine.m, engine.d, jacp, jacr, p_org, int(bid))
        jp_c = jacp[:, dof_adrs]
        jr_c = jacr[:, dof_adrs]
        dp = Pb[idx_b] - p_org[None, :]
        J_q = np.broadcast_to(r3 @ jp_c, (idx_b.size, dof)) + np.cross(dp, r3[None, :]) @ jr_c
        J[idx_b, 6 : 6 + dof] = J_q
        if include_scale and q_meas_raw is not None:
            J[idx_b, 6 + dof : 6 + 2 * dof] = J_q * q_meas_raw[None, :]
    return J


def compute_numerical_normal_jacobian(
    engine: MuJoCoContourEngine,
    samples: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    R_cb: np.ndarray,
    t_cb: np.ndarray,
    q_cad: np.ndarray,
    *,
    eps_trans: float = 1e-6,
    eps_rot: float = 1e-6,
    eps_q: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference normal projection Jacobian for verifying analytical Jacobians.

    Tracks the exact 3D body-local surface points attached to each contour pixel under perturbations.
    """
    dof = engine.hand_spec.dof
    u = samples["u"][valid_mask]
    v = samples["v"][valid_mask]
    nx = samples["nx"][valid_mask]
    ny = samples["ny"][valid_mask]
    z = samples["z"][valid_mask]
    gids = samples["gid"][valid_mask]
    n_pts = u.size
    J_num = np.zeros((n_pts, 6 + dof), dtype=np.float64)
    if n_pts == 0:
        return J_num

    engine.set_qpos_canonical(q_cad)
    xc = (u - engine.cx) * z / engine.fx
    yc = (v - engine.cy) * z / engine.fy
    Pc0 = np.stack([xc, yc, z], axis=1)
    Pb0 = (Pc0 - t_cb[None, :]) @ R_cb

    bids = engine.m.geom_bodyid[gids]
    # Express each 3D surface point in its owning body's local frame
    P_local = np.zeros_like(Pb0)
    for idx in range(n_pts):
        bid = int(bids[idx])
        R_wb = engine.d.xmat[bid].reshape(3, 3)
        p_wb = engine.d.xpos[bid]
        P_local[idx] = R_wb.T @ (Pb0[idx] - p_wb)

    def _eval_proj(R_c: np.ndarray, t_c: np.ndarray, q_c: np.ndarray) -> np.ndarray:
        engine.set_qpos_canonical(q_c)
        Pb = np.zeros_like(Pb0)
        for bid in np.unique(bids):
            mask_b = bids == bid
            R_wb = engine.d.xmat[int(bid)].reshape(3, 3)
            p_wb = engine.d.xpos[int(bid)]
            Pb[mask_b] = P_local[mask_b] @ R_wb.T + p_wb[None, :]
        Pc = Pb @ R_c.T + t_c[None, :]
        u_p = engine.fx * Pc[:, 0] / Pc[:, 2] + engine.cx
        v_p = engine.fy * Pc[:, 1] / Pc[:, 2] + engine.cy
        return nx * u_p + ny * v_p

    pivot_b = engine.hand_spec.palm_pivot_base_m
    for j in range(6):
        eps = eps_trans if j < 3 else eps_rot
        dx = np.zeros(6, dtype=np.float64)
        dx[j] = eps
        Rp, tp = perturb_T_cb_around_pivot(R_cb, t_cb, dx, pivot_b)
        Rm, tm = perturb_T_cb_around_pivot(R_cb, t_cb, -dx, pivot_b)
        J_num[:, j] = (_eval_proj(Rp, tp, q_cad) - _eval_proj(Rm, tm, q_cad)) / (2.0 * eps)

    for j in range(dof):
        dq = np.zeros(dof, dtype=np.float64)
        dq[j] = eps_q
        J_num[:, 6 + j] = (_eval_proj(R_cb, t_cb, q_cad + dq) - _eval_proj(R_cb, t_cb, q_cad - dq)) / (2.0 * eps_q)

    engine.set_qpos_canonical(q_cad)
    return J_num
