"""BrainCo Revo3 Ultra21 RS-485 driver supporting PASSIVE read-only and ACTIVE 50Hz MIT servo modes."""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import numpy as np

from dex_hand_eye_calib.drivers.hand_base import HandMode, HandRobotDriver, HandTelemetry
from dex_hand_eye_calib.models.hand_spec import HandModelSpec

EXPECTED_LAYOUT_ID = "Revo3Ultra21"
EXPECTED_LAYOUT_VERSION = 1


def _label(v: Any) -> str:
    return "" if v is None else str(v).rsplit(".", 1)[-1]


class Revo3SdkDriver(HandRobotDriver):
    """Unified BrainCo bc_revo3_sdk 2.3.x driver (supports right/left, passive & active 50Hz MIT).

    - Strictly returns raw encoder angles in canonical order (`read_raw_telemetry`) with NO
      hidden offset applied, eliminating double-offset bugs across calibration and deployment.
    - When armed in ACTIVE mode, runs a 50 Hz background servo keepalive task so the firmware's
      `command_timeout_ms` watchdog never trips while waiting for settle or capturing camera frames,
      while continuously monitoring current, tracking error, and motor faults.
    """

    def __init__(
        self,
        hand_spec: HandModelSpec,
        *,
        port: str | None = None,
        slave_id: int = 127,
        serial: str | None = None,
        kp: float = 2.2,
        kd: float = 0.20,
        servo_rate_hz: float = 50.0,
        max_tracking_error_deg: float = 45.0,
        max_feedback_current_a: float = 1.4,
        command_timeout_ms: int = 400,
    ) -> None:
        super().__init__(hand_spec)
        self.port = port
        self.slave_id = int(slave_id)
        self.expected_serial = serial
        self.kp = float(kp)
        self.kd = float(kd)
        self.servo_rate_hz = float(servo_rate_hz)
        self.max_tracking_error_rad = float(np.deg2rad(max_tracking_error_deg))
        self.max_feedback_current_a = float(max_feedback_current_a)
        self.command_timeout_ms = int(command_timeout_ms)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._io_lock: asyncio.Lock | None = None
        self._keepalive_task: asyncio.Task | None = None
        self._stop_servo_ev: asyncio.Event | None = None

        self._manager: Any = None
        self._hand: Any = None
        self._servo: Any = None
        self._hw_limits_deg: np.ndarray | None = None
        self._command_attempted = False

        self._state_lock = threading.Lock()
        self._target_sdk_deg: np.ndarray | None = None
        self._latest_telemetry: HandTelemetry | None = None
        self._fault_error: str | None = None

    def _start_loop(self) -> None:
        if self._loop is not None:
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="revo3-calib-io", daemon=True)
        self._thread.start()

    def _submit(self, coro: Any, timeout: float = 35.0) -> Any:
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def _check_healthy(self) -> None:
        with self._state_lock:
            err = self._fault_error
        if err is not None:
            raise RuntimeError(f"Revo3 safety fault: {err}")

    def connect(self, *, active: bool = False) -> dict[str, Any]:
        if self._mode != HandMode.DISCONNECTED:
            self.close()
        with self._state_lock:
            self._fault_error = None
            self._latest_telemetry = None
            self._target_sdk_deg = None
        self._start_loop()
        try:
            info = self._submit(self._async_connect(active=active), timeout=35.0)
            self._mode = HandMode.ACTIVE if active else HandMode.PASSIVE
            self.info = info
            return dict(info)
        except BaseException:
            self.close()
            raise

    async def _async_connect(self, *, active: bool) -> dict[str, Any]:
        try:
            from bc_revo3_sdk import main_mod as sdk
        except ImportError as exc:
            raise RuntimeError("bc-revo3-sdk is required for Revo3SdkDriver.") from exc

        self._io_lock = asyncio.Lock()
        self._stop_servo_ev = asyncio.Event()
        self._manager = sdk.Manager()
        opts = dict(
            port=self.port,
            slave_id=self.slave_id,
            protocol=sdk.ProtocolType.Modbus,
            modbus_baudrate=sdk.Rs485Baudrate.Baud5Mbps,
            broadcast=False,
        )
        matches = []
        for attempt in range(3):
            matches = await asyncio.wait_for(self._manager.discover(scan_all=True, **opts), 25.0)
            if not matches and self.port is not None:
                fallback_opts = dict(opts, port=None)
                matches = await asyncio.wait_for(self._manager.discover(scan_all=True, **fallback_opts), 25.0)
            if self.expected_serial:
                matches = [d for d in matches if d.serial_number == self.expected_serial]
            if matches:
                break
            await asyncio.sleep(0.4 * (attempt + 1))

        if not matches:
            raise RuntimeError(
                f"No matching Revo3 hand discovered (port={self.port}, slave_id={self.slave_id}, serial={self.expected_serial})."
            )
        if len(matches) > 1 and self.hand_spec.side in ("right", "left"):
            side_matches = [d for d in matches if _label(d.hand_side).lower() == self.hand_spec.side]
            if side_matches:
                matches = side_matches
        if len(matches) != 1:
            raise RuntimeError(f"Multiple Revo3 hands found; specify --port or --serial: {[d.serial_number for d in matches]}")

        ep = matches[0]
        self._hand = await asyncio.wait_for(self._manager.connect(ep), 15.0)
        try:
            rt_opts = self._hand.config.runtime_options
            rt_opts.state_subscription_period_ms = 5
            self._hand.config.set_runtime_options(rt_opts)
        except Exception:
            pass

        info, layout = self._hand.device_info, self._hand.joint_layout
        if info is None or layout is None or layout.joint_count != self.hand_spec.dof:
            raise RuntimeError(f"Unexpected Revo3 layout: {layout}")
        actual_side = _label(info.hand_side).lower()
        if self.hand_spec.side in ("right", "left") and actual_side != self.hand_spec.side:
            raise RuntimeError(
                f"Connected Revo3 side is {actual_side!r}, but loaded hand spec is {self.hand_spec.side!r}!"
            )

        fw = self._hand.firmware_info.controller_firmware_version
        cfg = await asyncio.wait_for(self._hand.config.snapshot(), 3.0)
        lo_deg = np.asarray(cfg.joint_min_position_deg, dtype=np.float64)
        hi_deg = np.asarray(cfg.joint_max_position_deg, dtype=np.float64)
        self._hw_limits_deg = np.column_stack((lo_deg, hi_deg))

        if active:
            await self._async_arm_mit(fw, info.product_code)

        return {
            "driver": "revo3_sdk",
            "serial": info.serial_number,
            "port": ep.port_name,
            "slave_id": ep.slave_id,
            "side": _label(info.hand_side),
            "model": _label(info.model),
            "product_code": info.product_code,
            "firmware": fw,
            "layout": layout.layout_id,
            "active_armed": bool(active),
        }

    def _parse_state(self, st: Any) -> HandTelemetry:
        q_sdk_rad = np.deg2rad(np.asarray(st.positions_deg, dtype=np.float64))
        if hasattr(st, "velocities_rad_s"):
            qd_sdk = np.asarray(st.velocities_rad_s, dtype=np.float64)
        else:
            qd_sdk = np.asarray(st.velocities_rpm, dtype=np.float64) * (np.pi / 30.0)
        eff_sdk = np.asarray(st.currents_ma, dtype=np.float64) / 1000.0
        return HandTelemetry(
            q_meas_raw_rad=self.hand_spec.hw_to_canonical_raw(q_sdk_rad),
            qvel_rad_s=self.hand_spec.hw_to_canonical_raw(qd_sdk),
            effort_a=eff_sdk[self.hand_spec.hw_to_canonical_indices],
            timestamp_s=time.monotonic(),
            meta={"operating_states": list(getattr(st, "operating_states", []))},
        )

    async def _async_arm_mit(self, firmware: str, product_code: str) -> None:
        health = await asyncio.wait_for(self._hand.health.snapshot(), 3.0)
        if health.system_state or health.error_code or health.faulted_motor_count:
            raise RuntimeError(f"Revo3 reports hardware fault; refusing ACTIVE arm: {health}")
        cfg = await asyncio.wait_for(self._hand.config.snapshot(), 3.0)
        if cfg.teaching_mode_enabled:
            raise RuntimeError("Revo3 teaching mode is enabled; disable before ACTIVE calibration.")

        st = await asyncio.wait_for(self._hand.state.snapshot(), 3.0)
        q_sdk_deg = np.asarray(st.positions_deg, dtype=np.float64)
        assert self._hw_limits_deg is not None
        hold_deg = np.clip(q_sdk_deg, self._hw_limits_deg[:, 0], self._hw_limits_deg[:, 1])
        init_dev_deg = float(np.max(np.abs(hold_deg - q_sdk_deg)))
        if init_dev_deg > 10.0:
            raise RuntimeError(
                f"Initial measured posture deviates {init_dev_deg:.2f} deg (>10 deg) from hardware limits; refusing arm."
            )

        # Validated UT2 0.1.5 / standard MIT preload -> recover -> fresh servo sequence
        self._command_attempted = True
        if firmware == "0.1.5" and product_code == "UT2":
            await asyncio.wait_for(self._hand.motion.software_stop(), 3.0)
        servo_pre = self._hand.motion.open_servo(command_timeout_ms=self.command_timeout_ms)
        try:
            await asyncio.wait_for(
                servo_pre.send_mit(
                    q_sdk_deg.tolist(), [0.0] * 21, [self.kp] * 21, [self.kd] * 21, [0.0] * 21
                ),
                2.0,
            )
        finally:
            servo_pre.close()

        cfg_chk = await asyncio.wait_for(self._hand.config.snapshot(), 3.0)
        if cfg_chk.software_stop_enabled:
            await asyncio.wait_for(self._hand.motion.recover_software_stop(), 3.0)

        self._servo = self._hand.motion.open_servo(command_timeout_ms=self.command_timeout_ms)
        await asyncio.wait_for(
            self._servo.send_mit(
                q_sdk_deg.tolist(), [0.0] * 21, [self.kp] * 21, [self.kd] * 21, [0.0] * 21
            ),
            2.0,
        )
        tel0 = self._parse_state(st)
        with self._state_lock:
            self._target_sdk_deg = q_sdk_deg.copy()
            self._latest_telemetry = tel0

        assert self._stop_servo_ev is not None
        self._stop_servo_ev.clear()
        self._keepalive_task = asyncio.create_task(self._servo_keepalive_loop(), name="revo3-50hz-keepalive")

        # Short 0.4s smooth ramp into hardware limits if any resting joint slightly sagged past 0 deg
        if init_dev_deg > 0.2:
            for step in range(1, 21):
                alpha = step / 20.0
                s_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                with self._state_lock:
                    self._target_sdk_deg = q_sdk_deg + s_alpha * (hold_deg - q_sdk_deg)
                await asyncio.sleep(0.02)
        else:
            await asyncio.sleep(0.4)
        self._check_healthy()
        tel1 = self._latest_telemetry
        if tel1 is not None:
            jump_deg = float(np.rad2deg(np.max(np.abs(tel1.q_meas_raw_rad - tel0.q_meas_raw_rad))))
            max_allowed = 2.5 + init_dev_deg
            if jump_deg > max_allowed:
                await self._async_estop()
                raise RuntimeError(
                    f"MIT takeover jump {jump_deg:.2f} deg exceeded {max_allowed:.2f} deg safety guard."
                )

    async def _servo_keepalive_loop(self) -> None:
        period = 1.0 / max(10.0, self.servo_rate_hz)
        assert self._io_lock is not None and self._stop_servo_ev is not None
        next_t = time.monotonic()
        try:
            while not self._stop_servo_ev.is_set() and self._servo is not None:
                async with self._io_lock:
                    if self._stop_servo_ev.is_set() or self._servo is None:
                        break
                    st = await asyncio.wait_for(self._hand.state.snapshot(), 1.0)
                    tel = self._parse_state(st)
                    op_states = np.asarray(tel.meta.get("operating_states", []), dtype=int)
                    if op_states.size and np.any(op_states & 0x3F):
                        raise RuntimeError(f"Motor fault in operating_states: {op_states.tolist()}")
                    curr_max = float(np.max(np.abs(tel.effort_a)))
                    if curr_max > self.max_feedback_current_a:
                        raise RuntimeError(
                            f"Over-current trip: {curr_max:.3f} A > {self.max_feedback_current_a:.2f} A"
                        )
                    with self._state_lock:
                        self._latest_telemetry = tel
                        tgt_deg = None if self._target_sdk_deg is None else self._target_sdk_deg.copy()

                    if tgt_deg is not None:
                        meas_sdk_deg = np.asarray(st.positions_deg, dtype=np.float64)
                        err_rad = float(np.deg2rad(np.max(np.abs(tgt_deg - meas_sdk_deg))))
                        if err_rad > self.max_tracking_error_rad:
                            raise RuntimeError(
                                f"Tracking error trip: {np.rad2deg(err_rad):.1f} deg > {np.rad2deg(self.max_tracking_error_rad):.1f} deg"
                            )
                        await asyncio.wait_for(
                            self._servo.send_mit(
                                tgt_deg.tolist(), [0.0] * 21, [self.kp] * 21, [self.kd] * 21, [0.0] * 21
                            ),
                            1.0,
                        )
                next_t += period
                sleep_s = next_t - time.monotonic()
                if sleep_s > 0:
                    try:
                        await asyncio.wait_for(self._stop_servo_ev.wait(), sleep_s)
                    except asyncio.TimeoutError:
                        pass
                else:
                    next_t = time.monotonic()
                    await asyncio.sleep(0)
        except Exception as exc:
            with self._state_lock:
                if self._fault_error is None:
                    self._fault_error = str(exc) or type(exc).__name__
            await self._async_estop()

    def read_raw_telemetry(self) -> HandTelemetry:
        if self._mode == HandMode.DISCONNECTED or self._hand is None:
            raise RuntimeError("Revo3SdkDriver is not connected.")
        self._check_healthy()
        if self._mode == HandMode.ACTIVE:
            # Return latest fresh 50 Hz keepalive telemetry without RS-485 contention
            with self._state_lock:
                tel = self._latest_telemetry
            if tel is not None and (time.monotonic() - tel.timestamp_s) < 0.25:
                return tel
        return self._submit(self._async_read_raw(), timeout=5.0)

    async def _async_read_raw(self) -> HandTelemetry:
        assert self._io_lock is not None
        async with self._io_lock:
            st = await asyncio.wait_for(self._hand.state.snapshot(), 2.0)
        tel = self._parse_state(st)
        with self._state_lock:
            self._latest_telemetry = tel
        return tel

    def command_raw_qpos(self, q_raw_canon_rad: np.ndarray) -> None:
        if self._mode != HandMode.ACTIVE or self._servo is None:
            raise RuntimeError("Revo3SdkDriver is not in ACTIVE mode; motor write blocked.")
        self._check_healthy()
        q_canon = np.asarray(q_raw_canon_rad, dtype=np.float64).reshape(self.hand_spec.dof)
        q_sdk_deg = np.rad2deg(self.hand_spec.canonical_raw_to_hw(q_canon))
        assert self._hw_limits_deg is not None
        q_sdk_deg = np.clip(q_sdk_deg, self._hw_limits_deg[:, 0], self._hw_limits_deg[:, 1])
        with self._state_lock:
            self._target_sdk_deg = q_sdk_deg

    async def _async_estop(self) -> None:
        if self._stop_servo_ev is not None:
            self._stop_servo_ev.set()
        task = self._keepalive_task
        if task is not None and task is not asyncio.current_task():
            self._keepalive_task = None
            try:
                await asyncio.wait_for(task, 2.0)
            except Exception:
                task.cancel()
        if self._servo is not None:
            try:
                self._servo.close()
            except Exception:
                pass
            self._servo = None
        if self._hand is not None and self._command_attempted:
            try:
                await asyncio.wait_for(self._hand.motion.software_stop(), 2.5)
                self._command_attempted = False
            except Exception:
                pass
        if self._mode == HandMode.ACTIVE:
            self._mode = HandMode.PASSIVE

    def estop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            try:
                self._submit(self._async_estop(), timeout=5.0)
            except Exception:
                pass
        if self._mode == HandMode.ACTIVE:
            self._mode = HandMode.PASSIVE

    async def _async_close(self) -> None:
        try:
            await self._async_estop()
        finally:
            if self._hand is not None:
                try:
                    await asyncio.wait_for(self._hand.close(), 3.0)
                except Exception:
                    pass
                self._hand = None
            if self._manager is not None:
                try:
                    await asyncio.wait_for(self._manager.close(), 3.0)
                except Exception:
                    pass
                self._manager = None

    def close(self) -> None:
        try:
            if self._loop is not None and self._loop.is_running():
                try:
                    self._submit(self._async_close(), timeout=8.0)
                except Exception:
                    pass
                self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2.0)
        finally:
            self._mode = HandMode.DISCONNECTED
            self._loop = None
            self._thread = None
