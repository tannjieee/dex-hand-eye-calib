"""Abstract dexterous hand driver with strict PASSIVE / ACTIVE safety state machine."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any

import numpy as np

from dex_hand_eye_calib.models.hand_spec import HandModelSpec
from dex_hand_eye_calib.models.safety import HandSafetyChecker


class HandMode(str, Enum):
    DISCONNECTED = "disconnected"
    PASSIVE = "passive"       # Read-only encoder feedback; motor writes physically blocked
    ACTIVE = "active"         # Armed servo control with limits, collision guard, and estop


@dataclass
class HandTelemetry:
    """Raw encoder telemetry in canonical joint order (NEVER pre-compensated with dq_0!)."""

    q_meas_raw_rad: np.ndarray     # (N,) canonical raw encoder angles
    qvel_rad_s: np.ndarray         # (N,) joint velocities
    effort_a: np.ndarray           # (N,) motor currents (Amps)
    timestamp_s: float
    meta: dict[str, Any] = field(default_factory=dict)


class HandRobotDriver(ABC):
    """Hardware-agnostic dexterous hand transport with mandatory raw-encoder semantics."""

    def __init__(self, hand_spec: HandModelSpec) -> None:
        self.hand_spec = hand_spec
        self._mode = HandMode.DISCONNECTED
        self.info: dict[str, Any] = {}
        self._safety: HandSafetyChecker | None = None

    @property
    def mode(self) -> HandMode:
        return self._mode

    @abstractmethod
    def connect(self, *, active: bool = False) -> dict[str, Any]:
        """Connect in PASSIVE (read-only, default) or ACTIVE (armed) mode."""

    @abstractmethod
    def read_raw_telemetry(self) -> HandTelemetry:
        """Read current raw encoder state in canonical joint order (without adding dq_0)."""

    @abstractmethod
    def command_raw_qpos(self, q_raw_canon_rad: np.ndarray) -> None:
        """Send target in canonical raw encoder space (must raise if mode != ACTIVE)."""

    @abstractmethod
    def estop(self) -> None:
        """Immediate software stop / torque release."""

    @abstractmethod
    def close(self) -> None:
        """Stop motion safely and release communication transport."""

    def sample_averaged_raw_qpos(
        self,
        num_samples: int = 12,
        interval_s: float = 0.015,
    ) -> tuple[np.ndarray, float, float]:
        """Average raw encoder readings; returns (q_meas_mean, max_std_deg, max_curr_a)."""
        qs, effs = [], []
        for _ in range(max(1, int(num_samples))):
            tel = self.read_raw_telemetry()
            qs.append(tel.q_meas_raw_rad.astype(np.float64))
            effs.append(np.abs(tel.effort_a).astype(np.float64))
            if interval_s > 0:
                time.sleep(interval_s)
        q_arr = np.stack(qs, axis=0)
        q_mean = np.mean(q_arr, axis=0)
        q_std_deg = float(np.rad2deg(np.max(np.std(q_arr, axis=0))))
        max_curr = float(np.max(np.mean(effs, axis=0)))
        return q_mean, q_std_deg, max_curr

    def wait_until_settled(self, timeout_s: float = 0.6, vel_thresh_rad_s: float = 0.05) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            tel = self.read_raw_telemetry()
            if float(np.max(np.abs(tel.qvel_rad_s))) < vel_thresh_rad_s:
                return
            time.sleep(0.03)

    def smoothstep_to_cad(
        self,
        q_goal_cad_rad: np.ndarray,
        *,
        dq_0_rad: np.ndarray | None = None,
        duration_s: float = 1.6,
        rate_hz: float = 50.0,
        limit_margin_deg: float = 1.0,
        check_collision: bool = True,
    ) -> np.ndarray:
        """Cosine-eased trajectory from current raw pose to desired CAD pose `q_goal_cad_rad`.

        Converts desired CAD angle -> raw encoder target via `q_cmd_raw = q_des_cad - dq_0`.
        Applies coupled safety guard in CAD space and hardware limits strictly in raw encoder space.
        """
        if self._mode != HandMode.ACTIVE:
            raise RuntimeError(f"Refusing motion command while hand is in {self._mode.value} mode.")

        dof = self.hand_spec.dof
        dq = np.zeros(dof, dtype=np.float64) if dq_0_rad is None else np.asarray(dq_0_rad, dtype=np.float64).reshape(dof)
        q_des_cad = np.asarray(q_goal_cad_rad, dtype=np.float64).reshape(dof).copy()

        if self._safety is None:
            self._safety = HandSafetyChecker(self.hand_spec, collision_margin_m=0.004)
        q_des_cad, _ = self._safety.clamp_coupled_guards(q_des_cad)

        limits = self.hand_spec.get_effective_limits_rad()
        margin = np.deg2rad(limit_margin_deg)
        lo_raw = limits[:, 0] + margin
        hi_raw = limits[:, 1] - margin
        q_goal_raw = np.clip(q_des_cad - dq, lo_raw, hi_raw)

        q_start_raw = self.read_raw_telemetry().q_meas_raw_rad.copy()
        _, start_clr_mm, _ = self._safety.check_pose_collision(q_start_raw + dq, min_finger_clearance_mm=1.5)
        n_steps = max(1, int(round(duration_s * rate_hz)))
        t0 = time.monotonic()
        last_safe = q_start_raw.copy()
        prev_clr_mm = start_clr_mm

        for i in range(1, n_steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / n_steps))
            q_step_raw = np.clip((1.0 - alpha) * q_start_raw + alpha * q_goal_raw, lo_raw, hi_raw)
            q_step_cad = q_step_raw + dq
            q_step_cad, clamped = self._safety.clamp_coupled_guards(q_step_cad)
            if clamped:
                q_step_raw = np.clip(q_step_cad - dq, lo_raw, hi_raw)
            if check_collision:
                is_col, clr_mm, pair = self._safety.check_pose_collision(q_step_raw + dq, min_finger_clearance_mm=1.5)
                # Allow escaping an initially tight resting pose if clearance is strictly increasing and non-penetrating
                escaping = (clr_mm >= -0.2) and (clr_mm >= prev_clr_mm - 0.05) and (start_clr_mm < 1.5)
                if is_col and not escaping:
                    raise RuntimeError(f"Online MuJoCo collision guard halted motion: {pair}")
                prev_clr_mm = clr_mm
            self.command_raw_qpos(q_step_raw)
            last_safe = q_step_raw
            sleep_s = t0 + i / rate_hz - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
        return last_safe

    def __enter__(self) -> HandRobotDriver:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
