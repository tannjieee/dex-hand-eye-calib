"""Joint-limit, coupled-envelope, and continuous MuJoCo self-collision safety verifier."""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from dex_hand_eye_calib.models.hand_spec import HandModelSpec


# Exact 0 mm unified-SDF physical collision envelope: MCP_max(CMP, CMR) in degrees for Revo3 right hand.
_THUMB_CMP_STEP_DEG = 5.0
_THUMB_CMR_STEP_DEG = 5.0
_REVO3_THUMB_MCP_MAX_TABLE_DEG: np.ndarray = np.array(
    [
        [76.0, 76.0, 76.0, 76.0, 71.1, 65.1, 58.1, 53.2, 48.7, 47.6, 44.0, 42.8, 41.5, 40.2, 40.5, 39.8, 39.6, 40.4, 39.9, 39.5, 39.3, 39.0],
        [76.0, 76.0, 76.0, 76.0, 76.0, 68.7, 60.0, 54.4, 50.1, 45.9, 44.8, 42.7, 41.7, 40.9, 40.6, 40.6, 40.4, 40.7, 40.8, 40.6, 41.0, 41.1],
        [76.0, 76.0, 76.0, 76.0, 76.0, 69.7, 64.4, 56.3, 51.6, 47.3, 45.5, 43.9, 42.1, 41.3, 41.9, 41.8, 42.0, 41.3, 41.2, 42.0, 41.1, 41.2],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 66.4, 59.7, 55.4, 52.4, 47.4, 43.8, 42.7, 42.6, 42.3, 42.4, 42.4, 42.0, 42.5, 42.2, 41.9, 42.8],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 72.0, 62.6, 58.2, 53.4, 49.8, 46.6, 45.4, 43.4, 42.9, 43.4, 43.4, 43.3, 42.7, 42.9, 43.1, 43.1],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.4, 68.3, 61.3, 55.5, 53.7, 48.6, 47.2, 45.0, 44.2, 45.3, 43.5, 43.9, 44.4, 44.6, 45.0, 43.3],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 73.3, 66.7, 60.4, 56.8, 52.8, 50.7, 48.8, 47.0, 46.6, 46.9, 46.5, 45.7, 46.8, 46.7, 46.6],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 71.1, 65.1, 60.6, 56.9, 53.8, 51.5, 49.8, 49.2, 48.6, 49.0, 48.7, 47.6, 49.4, 47.8],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.7, 71.2, 64.1, 60.6, 57.8, 54.5, 53.1, 51.0, 51.0, 51.0, 49.6, 50.5, 50.9, 50.4],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.0, 67.4, 64.1, 60.1, 58.8, 56.6, 55.5, 54.7, 53.4, 52.8, 53.6, 53.3, 53.5],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 71.0, 68.1, 65.5, 62.4, 60.1, 58.1, 57.6, 56.3, 55.4, 56.4, 55.9, 56.0],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 75.1, 73.7, 69.8, 66.7, 64.3, 61.6, 60.0, 59.1, 59.0, 59.7, 58.8, 59.8],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.2, 71.9, 69.7, 67.5, 65.0, 64.2, 63.1, 63.1, 61.8, 61.5, 62.6],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.6, 72.9, 70.1, 69.1, 67.4, 66.1, 65.4, 65.5, 65.7, 65.8],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.7, 72.4, 71.3, 70.0, 68.8, 69.5, 68.2, 68.3, 68.4],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 74.3, 73.3, 73.5, 71.8, 71.6, 71.2, 71.2, 72.5],
        [76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 75.4, 74.7, 74.4, 74.6, 73.4, 73.5, 73.5, 74.5],
        [74.0, 75.4, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 75.7, 75.1, 76.0, 76.0, 75.2, 76.0],
        [66.8, 68.7, 70.1, 72.6, 73.8, 75.4, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0, 76.0],
        [59.3, 61.9, 62.8, 64.5, 66.1, 69.1, 70.0, 72.6, 73.5, 74.3, 74.9, 74.6, 74.6, 74.8, 74.6, 75.5, 75.9, 76.0, 76.0, 76.0, 76.0, 76.0],
        [51.4, 53.0, 55.0, 55.8, 57.9, 60.8, 63.1, 64.5, 66.5, 68.4, 70.0, 70.9, 71.9, 72.3, 72.2, 73.6, 74.3, 73.9, 76.0, 76.0, 76.0, 76.0],
        [42.6, 43.9, 45.2, 46.3, 49.3, 51.5, 53.7, 55.5, 58.5, 61.2, 62.9, 64.7, 66.2, 67.7, 68.8, 70.0, 72.5, 72.5, 73.9, 74.0, 75.8, 76.0],
        [32.4, 32.8, 34.7, 34.8, 38.4, 39.5, 42.9, 46.1, 48.8, 51.2, 54.0, 57.1, 59.7, 61.4, 64.5, 66.4, 69.3, 70.5, 72.1, 73.5, 75.3, 76.0],
    ],
    dtype=np.float64,
)


def max_safe_revo3_thumb_mcp_rad(cmp_rad: float, cmr_rad: float) -> float:
    """Return collision-free upper bound on Revo3 thumb_MCP (rad) given (CMP, CMR)."""
    cmp_deg = math.degrees(float(cmp_rad))
    cmr_deg = math.degrees(float(cmr_rad))
    nx, ny = _REVO3_THUMB_MCP_MAX_TABLE_DEG.shape
    x = min(max(cmp_deg / _THUMB_CMP_STEP_DEG, 0.0), nx - 1.000001)
    y = min(max(cmr_deg / _THUMB_CMR_STEP_DEG, 0.0), ny - 1.000001)
    ix, iy = int(x), int(y)
    tx, ty = x - ix, y - iy
    t = _REVO3_THUMB_MCP_MAX_TABLE_DEG
    mcp_max_deg = (
        (1.0 - tx) * (1.0 - ty) * t[ix, iy]
        + tx * (1.0 - ty) * t[ix + 1, iy]
        + (1.0 - tx) * ty * t[ix, iy + 1]
        + tx * ty * t[ix + 1, iy + 1]
    )
    return math.radians(mcp_max_deg)


@dataclass
class SafetyCheckReport:
    passed: bool
    min_finger_clearance_mm: float
    worst_pair: str
    issues: list[str]


class HandSafetyChecker:
    """MuJoCo continuous-trajectory self-collision, limit, and coupled-envelope verifier."""

    def __init__(self, hand_spec: HandModelSpec, *, collision_margin_m: float = 0.012) -> None:
        self.hand_spec = hand_spec
        self.m, self.d, self.qpos_adrs, _ = hand_spec.compile_mujoco()
        self.m.geom_margin[:] = float(collision_margin_m)
        self.limits_rad = hand_spec.get_effective_limits_rad()

    def _is_adjacent(self, b1: int, b2: int) -> bool:
        p1, p2 = int(self.m.body_parentid[b1]), int(self.m.body_parentid[b2])
        return b1 == b2 or p1 == b2 or p2 == b1 or (p1 == p2 and p1 != 0)

    def clamp_coupled_guards(self, q_cad_rad: np.ndarray) -> tuple[np.ndarray, bool]:
        """Enforce model-specific coupled kinematic safety guards (e.g. Revo3 thumb-palm SDF)."""
        q = np.asarray(q_cad_rad, dtype=np.float64).copy()
        if self.hand_spec.thumb_palm_guard_type in ("revo3_right_sdf", "revo3_left_sdf"):
            # Canonical indices 0=CMP, 1=CMR, 2=MCP
            cmr_val = q[1] if self.hand_spec.thumb_palm_guard_type == "revo3_right_sdf" else max(0.0, q[1] + 0.4224)
            cap = max_safe_revo3_thumb_mcp_rad(q[0], cmr_val)
            if q[2] > cap:
                q[2] = cap
                return q, True
        return q, False

    def check_pose_collision(
        self,
        q_cad_rad: np.ndarray,
        *,
        min_finger_clearance_mm: float = 2.0,
        min_palm_mcp_clearance_mm: float = 1.5,
    ) -> tuple[bool, float, str]:
        """Check single posture in MuJoCo; returns (is_collision, min_finger_clr_mm, worst_pair)."""
        self.d.qpos[self.qpos_adrs] = np.asarray(q_cad_rad, dtype=np.float64)
        mujoco.mj_forward(self.m, self.d)
        socket_pats = self.hand_spec.collision_base_socket_patterns

        min_clr = 999.0
        worst = "none"
        collided = False

        for ci in range(self.d.ncon):
            con = self.d.contact[ci]
            b1 = int(self.m.geom_bodyid[con.geom1])
            b2 = int(self.m.geom_bodyid[con.geom2])
            if self._is_adjacent(b1, b2):
                continue
            bn1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
            bn2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
            if ("palm" in bn1 and any(k in bn2 for k in socket_pats)) or (
                "palm" in bn2 and any(k in bn1 for k in socket_pats)
            ):
                continue
            f1 = bn1.split("_")[1] if "_" in bn1 else ""
            f2 = bn2.split("_")[1] if "_" in bn2 else ""
            if f1 and f1 == f2 and any(k in bn1 for k in ("MPR", "CMP", "CMR")) and any(k in bn2 for k in ("MCP", "CMR")):
                continue

            is_palm_mcp = ("palm" in bn1 and "_MCP_" in bn2) or ("palm" in bn2 and "_MCP_" in bn1)
            clr_mm = float(con.dist * 1000.0)
            req_mm = min_palm_mcp_clearance_mm if is_palm_mcp else min_finger_clearance_mm
            if not is_palm_mcp and clr_mm < min_clr:
                min_clr = clr_mm
                worst = f"{bn1} <-> {bn2} ({clr_mm:.2f} mm)"
            if clr_mm < req_mm:
                collided = True
                if is_palm_mcp and clr_mm < min_clr:
                    worst = f"{bn1} <-> {bn2} ({clr_mm:.2f} mm)"
        return collided, min_clr, worst

    def verify_sequence(
        self,
        poses: list[tuple[str, np.ndarray]],
        *,
        min_finger_clearance_mm: float = 5.0,
        limit_margin_deg: float = 3.0,
        transition_steps: int = 20,
    ) -> SafetyCheckReport:
        """Verify joint limits, coupled guards, and zero self-collision across poses & transitions."""
        issues: list[str] = []
        lo_deg = np.rad2deg(self.limits_rad[:, 0])
        hi_deg = np.rad2deg(self.limits_rad[:, 1])

        for name, q in poses:
            q_deg = np.rad2deg(q)
            for j in range(self.hand_spec.dof):
                if q_deg[j] < lo_deg[j] + limit_margin_deg or q_deg[j] > hi_deg[j] - limit_margin_deg:
                    issues.append(
                        f"LIMIT {name} {self.hand_spec.canonical_joint_names[j]}={q_deg[j]:.1f} deg "
                        f"(allowed [{lo_deg[j] + limit_margin_deg:.1f}, {hi_deg[j] - limit_margin_deg:.1f}])"
                    )
            if self.hand_spec.thumb_palm_guard_type == "revo3_right_sdf":
                cap_deg = math.degrees(max_safe_revo3_thumb_mcp_rad(q[0], q[1]))
                if q_deg[2] > cap_deg - 6.0:
                    issues.append(f"THUMB_GUARD {name}: MCP={q_deg[2]:.1f} > cap-6={cap_deg - 6.0:.1f}")

        open_pose = (
            self.hand_spec.open_pose_rad
            if self.hand_spec.open_pose_rad is not None
            else np.zeros(self.hand_spec.dof, dtype=np.float64)
        )
        seq = [("START_OPEN", open_pose)] + poses + [("END_OPEN", open_pose)]

        min_clr_overall = 999.0
        worst_overall = "none"
        for i in range(len(seq) - 1):
            n0, q0 = seq[i]
            n1, q1 = seq[i + 1]
            for s in np.linspace(0.0, 1.0, transition_steps):
                q = (1.0 - s) * q0 + s * q1
                if self.hand_spec.thumb_palm_guard_type == "revo3_right_sdf":
                    cap_deg = math.degrees(max_safe_revo3_thumb_mcp_rad(q[0], q[1]))
                    if math.degrees(q[2]) > cap_deg - 4.0:
                        issues.append(f"TRANS_THUMB {n0}->{n1} s={s:.2f}: MCP={math.degrees(q[2]):.1f} > {cap_deg - 4.0:.1f}")
                is_col, clr_mm, pair = self.check_pose_collision(
                    q, min_finger_clearance_mm=min_finger_clearance_mm, min_palm_mcp_clearance_mm=2.0
                )
                if clr_mm < min_clr_overall:
                    min_clr_overall = clr_mm
                    worst_overall = f"{n0}->{n1} s={s:.2f}: {pair}"
                if is_col:
                    issues.append(f"COLLISION/TIGHT {n0}->{n1} s={s:.2f}: {pair} (req>={min_finger_clearance_mm:.1f}mm)")

        return SafetyCheckReport(
            passed=len(issues) == 0,
            min_finger_clearance_mm=min_clr_overall,
            worst_pair=worst_overall,
            issues=issues,
        )
