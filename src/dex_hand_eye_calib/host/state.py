"""Thread-safe controller state & real-time MuJoCo overlay engine for the Host Workstation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from dex_hand_eye_calib.core.pinhole import (
    IdealPinholeRectifier,
    apply_manual_delta_to_T_bc,
    look_at_T_cb,
)
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    CameraIntrinsics,
    FrameBundle,
    ObservabilityReport,
    PoseObservation,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.camera_base import CameraSource
from dex_hand_eye_calib.drivers.hand_base import HandMode, HandRobotDriver
from dex_hand_eye_calib.drivers.hand_sim import SimulatedCalibrationRig
from dex_hand_eye_calib.io.dataset import (
    load_dataset,
    load_extrinsics_any,
    load_joint_zeros_any,
    save_dataset,
)
from dex_hand_eye_calib.io.report import (
    generate_before_after_grids,
    render_overlay_bgr,
    save_calibration_report,
)
from dex_hand_eye_calib.models.hand_spec import (
    BUILTIN_CAMERAS_DIR,
    BUILTIN_HANDS_DIR,
    BUILTIN_POSES_DIR,
    HandModelSpec,
    load_hand_spec,
)
from dex_hand_eye_calib.models.pose_planner import CalibrationPose, load_pose_library
from dex_hand_eye_calib.models.safety import HandSafetyChecker
from dex_hand_eye_calib.pipeline import (
    BUILTIN_PIPELINES_DIR,
    CalibrationPipeline,
    QualityGateSpec,
    create_camera,
    create_hand_driver,
    evaluate_quality_gates,
    list_plugins,
    run_exporter,
)

PKG_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_DIR = PKG_ROOT / "runs"


@dataclass
class TaskStatus:
    running: bool = False
    kind: str = ""
    message: str = "空闲待机"
    progress: float = 0.0
    step_cur: int = 0
    step_total: int = 0
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "kind": self.kind,
            "message": self.message,
            "progress": round(float(self.progress), 3),
            "step_cur": int(self.step_cur),
            "step_total": int(self.step_total),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class _LiveSimCamera(CameraSource):
    """Lightweight live simulated camera rendering MuJoCo frames on demand for hardware-free UI demos."""

    def __init__(self, controller: "CalibrationHostController", *, width: int = 640, height: int = 480, fx: float = 480.0) -> None:
        self._ctrl = controller
        self._intr = CameraIntrinsics(
            width=width, height=height, fx=fx, fy=fx, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0
        )
        self._tls = threading.local()
        self._T_cb_gt: SE3Transform | None = None
        self._T_bc_gt: SE3Transform | None = None
        self._open = False

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def open(self) -> dict[str, Any]:
        spec = self._ctrl.hand_spec
        self._T_cb_gt = look_at_T_cb(np.array([0.32, -0.05, 0.22]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))
        self._T_bc_gt = self._T_cb_gt.inverse()
        self._open = True
        return {"driver": "sim_live", "width": self._intr.width, "height": self._intr.height}

    def close(self) -> None:
        self._open = False
        eng = getattr(self._tls, "engine", None)
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
            self._tls.engine = None

    def read_frame(self, timeout_ms: int = 2000) -> FrameBundle | None:
        if not self._open:
            return None
        eng = getattr(self._tls, "engine", None)
        if eng is None:
            eng = MuJoCoContourEngine(self._ctrl.hand_spec, self._intr, enable_rgb=True)
            assert self._T_cb_gt is not None
            eng.set_camera_from_T_cb(self._T_cb_gt.R, self._T_cb_gt.t)
            self._tls.engine = eng
        with self._ctrl._lock:
            q_true = self._ctrl.q_meas_raw_rad + self._ctrl.dq_0_rad
        rgb = eng.render_rgb(q_true)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return FrameBundle(
            gray=gray,
            rgb=rgb,
            depth_m=None,
            intrinsics=self._intr,
            optical_frame="sim_optical_frame",
            timestamp_s=time.monotonic(),
            meta={"driver": "sim_live"},
        )

    @property
    def gt_T_bc(self) -> SE3Transform | None:
        return self._T_bc_gt


class CalibrationHostController:
    """Central thread-safe workstation controller bridging hardware, solver, pipeline, and Web UI."""

    def __init__(
        self,
        *,
        hand_name: str = "revo3_right",
        out_root: Path | None = None,
        init_extrinsics: Path | None = None,
        init_zeros: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cancel_ev = threading.Event()
        self._shutdown_ev = threading.Event()

        self.out_root = (out_root or DEFAULT_RUNS_DIR / "host_sessions").resolve()
        self.out_root.mkdir(parents=True, exist_ok=True)

        self.hand_spec: HandModelSpec = load_hand_spec(hand_name)
        self._safety = HandSafetyChecker(self.hand_spec, collision_margin_m=0.003)

        # Camera state
        self.camera: CameraSource | None = None
        self.camera_type: str = "disconnected"
        self.camera_info: dict[str, Any] = {}
        self._cam_stop_ev = threading.Event()
        self._cam_io_lock = threading.Lock()
        self._cam_thread: threading.Thread | None = None
        self._rectifier: IdealPinholeRectifier | None = None
        self._overlay_tls = threading.local()
        self._overlay_gen: int = 0
        self.cam_fps: float = 0.0

        # Offline dataset playback state
        self._offline_obs: list[PoseObservation] = []
        self._offline_idx: int = 0
        self._offline_dataset_path: str | None = None

        # Hand driver state
        self.hand_driver: HandRobotDriver | None = None
        self.hand_driver_type: str = "disconnected"
        self.hand_info: dict[str, Any] = {}
        self.hand_mode: str = "disconnected"  # disconnected | passive | active
        self._hand_stop_ev = threading.Event()
        self._hand_thread: threading.Thread | None = None

        # Live kinematic & transform state
        self.q_meas_raw_rad = (
            self.hand_spec.open_pose_rad.copy()
            if self.hand_spec.open_pose_rad is not None
            else np.zeros(self.hand_spec.dof, dtype=np.float64)
        )
        self.effort_a = np.zeros(self.hand_spec.dof, dtype=np.float64)
        self.dq_0_rad = np.zeros(self.hand_spec.dof, dtype=np.float64)
        self.dq_0_orig_rad = np.zeros(self.hand_spec.dof, dtype=np.float64)
        self.T_bc_orig = SE3Transform.identity()
        self.T_bc_base = SE3Transform.identity()
        self.manual_delta: dict[str, float] = {
            "dx": 0.0, "dy": 0.0, "dz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0
        }
        self.frame_mode: str = "hand"  # "hand" | "camera"

        # Overlay display flags
        self.overlay_cfg: dict[str, bool] = {
            "use_zero_corr": True,
            "show_ref": True,
            "show_seams": True,
            "show_blend": False,
            "show_axes": True,
            "show_tips": False,
        }

        # Live buffers
        self.latest_frame_ideal: FrameBundle | None = None
        self.latest_jpeg: bytes | None = None
        self.latest_vis_bgr: np.ndarray | None = None
        self.latest_frame_seq: int = 0

        # Multi-pose pool & results
        self.pose_pool: list[PoseObservation] = []
        self.last_result: CalibrationResult | None = None
        self.last_result_dict: dict[str, Any] | None = None
        self.last_overlays: dict[str, str] = {}
        self.last_gate_eval: dict[str, Any] | None = None
        self.last_safety_report: dict[str, Any] | None = None
        self.last_pipeline_summary: dict[str, Any] | None = None

        # Active pose presets cache
        self.active_poses_name: str = "revo3_right_d405_8"
        self.presets: list[CalibrationPose] = self._safe_load_presets(self.active_poses_name)

        # Background task & logs
        self.task = TaskStatus()
        self._logs: deque[dict[str, str]] = deque(maxlen=250)

        # Load optional initial files
        if init_extrinsics and Path(init_extrinsics).is_file():
            self.load_extrinsics_from_path(str(init_extrinsics))
        if init_zeros and Path(init_zeros).is_file():
            self.load_zeros_from_path(str(init_zeros))

        self.log("INFO", f"上位机控制器已就绪 · 手部模型: {self.hand_spec.name} ({self.hand_spec.dof}-DoF) · 默认只读安全待机")

    # ------------------------------------------------------------------
    # Logging & Helpers
    # ------------------------------------------------------------------
    def log(self, level: str, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._logs.append({"ts": ts, "level": level.upper(), "msg": str(msg)})

    def _safe_load_presets(self, name: str) -> list[CalibrationPose]:
        try:
            return load_pose_library(name, self.hand_spec)
        except Exception:
            return []

    def current_T_bc(self) -> SE3Transform:
        with self._lock:
            d = self.manual_delta
            if all(abs(d[k]) < 1e-9 for k in d):
                return SE3Transform(self.T_bc_base.R.copy(), self.T_bc_base.t.copy())
            return apply_manual_delta_to_T_bc(
                self.T_bc_base,
                pivot_base=self.hand_spec.palm_pivot_base_m,
                delta_mm=(d["dx"], d["dy"], d["dz"]),
                delta_rpy_deg=(d["rx"], d["ry"], d["rz"]),
                frame=self.frame_mode,
            )

    def _ensure_overlay_engine(self, intr: CameraIntrinsics) -> MuJoCoContourEngine:
        key = (self._overlay_gen, intr.width, intr.height, round(float(intr.fx), 3))
        eng = getattr(self._overlay_tls, "engine", None)
        cur_key = getattr(self._overlay_tls, "key", None)
        if eng is not None and cur_key == key:
            return eng
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
        eng = MuJoCoContourEngine(self.hand_spec, intr, enable_rgb=True)
        self._overlay_tls.engine = eng
        self._overlay_tls.key = key
        return eng

    def _render_frame_overlay(self, frame_ideal: FrameBundle) -> None:
        try:
            eng = self._ensure_overlay_engine(frame_ideal.intrinsics)
            with self._lock:
                q_raw = self.q_meas_raw_rad.copy()
                dq = self.dq_0_rad.copy()
                dq_orig = self.dq_0_orig_rad.copy()
                T_cur = self.current_T_bc()
                T_ref = self.T_bc_orig if self.overlay_cfg["show_ref"] else None
                cfg = dict(self.overlay_cfg)
            vis = render_overlay_bgr(
                eng,
                frame_ideal,
                q_raw,
                dq,
                T_cur,
                T_bc_ref=T_ref,
                dq_0_ref_rad=dq_orig if T_ref is not None else None,
                use_zero_corr=cfg["use_zero_corr"],
                show_seams=cfg["show_seams"],
                show_3d_blend=cfg["show_blend"],
                show_axes=cfg["show_axes"],
                show_tips=cfg["show_tips"],
            )
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok:
                with self._lock:
                    self.latest_vis_bgr = vis
                    self.latest_jpeg = buf.tobytes()
                    self.latest_frame_seq += 1
        except Exception as exc:
            self.log("WARN", f"渲染叠加帧失败: {exc}")

    # ------------------------------------------------------------------
    # Camera Lifecycle
    # ------------------------------------------------------------------
    def connect_camera(
        self,
        camera_type: str,
        *,
        camera_config: str | None = None,
        dataset_path: str | None = None,
    ) -> dict[str, Any]:
        self.disconnect_camera()
        ct = camera_type.lower().strip()

        if ct == "offline":
            if not dataset_path:
                raise ValueError("离线回放模式需要指定 dataset.json 路径")
            ds_p = Path(dataset_path).expanduser().resolve()
            cam_cfg = Path(camera_config).expanduser().resolve() if camera_config else None
            obs, meta = load_dataset(ds_p, self.hand_spec, camera_config=cam_cfg)
            if not obs:
                raise RuntimeError(f"数据集为空: {ds_p}")
            with self._lock:
                self._offline_obs = obs
                self._offline_idx = 0
                self._offline_dataset_path = str(ds_p)
                self.camera_type = "offline"
                self.camera_info = {
                    "driver": "offline_dataset",
                    "dataset": str(ds_p),
                    "num_poses": len(obs),
                    "width": obs[0].frame.intrinsics.width,
                    "height": obs[0].frame.intrinsics.height,
                }
                self._rectifier = IdealPinholeRectifier(obs[0].frame.intrinsics)
            self.select_offline_frame(0)
            self.log("INFO", f"已加载离线数据集 ({len(obs)} 帧): {ds_p}")
            return self.camera_info

        if ct == "sim":
            sim_cam = _LiveSimCamera(self)
            info = sim_cam.open()
            with self._lock:
                self.camera = sim_cam
                self.camera_type = "sim"
                self.camera_info = info
                if sim_cam.gt_T_bc is not None and np.allclose(self.T_bc_base.as_matrix(), np.eye(4)):
                    self.T_bc_orig = sim_cam.gt_T_bc
                    self.T_bc_base = SE3Transform(sim_cam.gt_T_bc.R.copy(), sim_cam.gt_T_bc.t.copy())
            self._start_camera_loop()
            self.log("INFO", "已启动 MuJoCo 实时仿真相机 (640x480)")
            return info

        # Live physical camera via plugin registry (d405, hikrobot, custom)
        cfg_p = Path(camera_config).expanduser().resolve() if camera_config else None
        cam = create_camera(ct, camera_config=cfg_p)
        info = cam.open()
        with self._lock:
            self.camera = cam
            self.camera_type = ct
            self.camera_info = info
        self._start_camera_loop()
        self.log("INFO", f"已连接实机相机 [{ct}]: {info}")
        return info

    def _start_camera_loop(self) -> None:
        self._cam_stop_ev.clear()
        self._cam_thread = threading.Thread(target=self._camera_loop, name="host-cam-loop", daemon=True)
        self._cam_thread.start()

    def _camera_loop(self) -> None:
        t_prev = time.monotonic()
        while not self._cam_stop_ev.is_set() and not self._shutdown_ev.is_set():
            cam = self.camera
            if cam is None:
                break
            try:
                with self._cam_io_lock:
                    raw_frame = cam.read_frame(timeout_ms=1000)
                if raw_frame is None:
                    continue
                if self._rectifier is None or (
                    self._rectifier.src.width != raw_frame.intrinsics.width
                    or self._rectifier.src.height != raw_frame.intrinsics.height
                    or abs(self._rectifier.src.fx - raw_frame.intrinsics.fx) > 1e-2
                ):
                    self._rectifier = IdealPinholeRectifier(raw_frame.intrinsics)
                ideal = self._rectifier.rectify_frame(raw_frame)
                now = time.monotonic()
                dt = max(1e-3, now - t_prev)
                t_prev = now
                with self._lock:
                    self.latest_frame_ideal = ideal
                    self.cam_fps = 0.85 * self.cam_fps + 0.15 * (1.0 / dt)
                self._render_frame_overlay(ideal)
                if self.camera_type == "sim":
                    time.sleep(0.04)
            except Exception as exc:
                self.log("ERROR", f"相机取流异常: {exc}")
                time.sleep(0.25)

    def select_offline_frame(self, idx: int) -> dict[str, Any]:
        with self._lock:
            if not self._offline_obs:
                raise RuntimeError("当前未加载离线数据集")
            idx = int(idx) % len(self._offline_obs)
            self._offline_idx = idx
            obs = self._offline_obs[idx]
            if self._rectifier is None or self._rectifier.src.width != obs.frame.intrinsics.width:
                self._rectifier = IdealPinholeRectifier(obs.frame.intrinsics)
            ideal = self._rectifier.rectify_frame(obs.frame)
            self.latest_frame_ideal = ideal
            self.q_meas_raw_rad = obs.q_meas_raw_rad.copy()
        self._render_frame_overlay(ideal)
        return {"index": idx, "name": obs.name, "split": obs.split, "total": len(self._offline_obs)}

    def rerender_current_frame(self) -> None:
        with self._lock:
            ideal = self.latest_frame_ideal
        if ideal is not None:
            self._render_frame_overlay(ideal)

    def disconnect_camera(self) -> None:
        self._cam_stop_ev.set()
        if self._cam_thread is not None and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=2.5)
        self._cam_thread = None
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception:
                pass
            self.camera = None
        with self._lock:
            self.camera_type = "disconnected"
            self.camera_info = {}
            self.cam_fps = 0.0
            self._offline_obs = []
            self._offline_dataset_path = None
        self.log("INFO", "相机已断开")

    # ------------------------------------------------------------------
    # Hand Lifecycle & Safety
    # ------------------------------------------------------------------
    def switch_hand_spec(self, hand_name: str) -> dict[str, Any]:
        self.disconnect_hand()
        spec = load_hand_spec(hand_name)
        with self._lock:
            self.hand_spec = spec
            self._safety = HandSafetyChecker(spec, collision_margin_m=0.003)
            self.q_meas_raw_rad = (
                spec.open_pose_rad.copy() if spec.open_pose_rad is not None else np.zeros(spec.dof)
            )
            self.effort_a = np.zeros(spec.dof)
            self.dq_0_rad = np.zeros(spec.dof)
            self.dq_0_orig_rad = np.zeros(spec.dof)
            self._overlay_gen += 1
        self.log("INFO", f"已切换手部模型: {spec.name} ({spec.dof}-DoF)")
        self.rerender_current_frame()
        return {"name": spec.name, "dof": spec.dof, "side": spec.side}

    def connect_hand(
        self,
        *,
        driver_type: str = "revo3_sdk",
        port: str | None = None,
        serial: str | None = None,
    ) -> dict[str, Any]:
        self.disconnect_hand()
        drv = create_hand_driver(driver_type, self.hand_spec, port=port or None, serial=serial or None)
        if drv is None:
            raise ValueError(f"手部驱动 {driver_type!r} 为空")
        info = drv.connect(active=False)
        with self._lock:
            self.hand_driver = drv
            self.hand_driver_type = driver_type
            self.hand_info = info
            self.hand_mode = "passive"
        self._hand_stop_ev.clear()
        self._hand_thread = threading.Thread(target=self._hand_poll_loop, name="host-hand-poll", daemon=True)
        self._hand_thread.start()
        self.log("INFO", f"已连接灵巧手 [{driver_type}]（PASSIVE 只读安全模式）: serial={info.get('serial')}")
        return info

    def _hand_poll_loop(self) -> None:
        while not self._hand_stop_ev.is_set() and not self._shutdown_ev.is_set():
            drv = self.hand_driver
            if drv is None:
                break
            try:
                tel = drv.read_raw_telemetry()
                with self._lock:
                    self.q_meas_raw_rad = tel.q_meas_raw_rad.copy()
                    if tel.effort_a is not None:
                        self.effort_a = tel.effort_a.copy()
                    self.hand_mode = "active" if drv.mode == HandMode.ACTIVE else "passive"
                if self.camera_type == "offline":
                    self.rerender_current_frame()
            except Exception as exc:
                self.log("WARN", f"手部遥测读取警告: {exc}")
                time.sleep(0.3)
            time.sleep(0.05)

    def arm_hand(self) -> dict[str, Any]:
        if self.hand_driver is None:
            raise RuntimeError("尚未连接灵巧手，请先以 PASSIVE 模式连接")
        if self.hand_driver.mode == HandMode.ACTIVE:
            return {"mode": "active"}
        # Re-connect in active MIT mode cleanly
        drv = self.hand_driver
        self._hand_stop_ev.set()
        if self._hand_thread is not None and self._hand_thread.is_alive():
            self._hand_thread.join(timeout=2.0)
        try:
            drv.close()
        except Exception:
            pass
        info = drv.connect(active=True)
        with self._lock:
            self.hand_info = info
            self.hand_mode = "active"
        self._hand_stop_ev.clear()
        self._hand_thread = threading.Thread(target=self._hand_poll_loop, name="host-hand-poll", daemon=True)
        self._hand_thread.start()
        self.log("WARN", "灵巧手已上电解锁 ACTIVE MIT 模式（随时可按 Esc 急停）")
        return {"mode": "active", "hand_info": info}

    def disarm_hand(self) -> dict[str, Any]:
        self._cancel_ev.set()
        if self.hand_driver is not None:
            try:
                self.hand_driver.estop()
            except Exception as exc:
                self.log("ERROR", f"释放力矩异常: {exc}")
        with self._lock:
            if self.hand_driver is not None:
                self.hand_mode = "passive"
        self.log("INFO", "已触发 software_stop() 释放力矩，恢复 PASSIVE 只读安全待机")
        return {"mode": self.hand_mode}

    def estop(self) -> dict[str, Any]:
        self._cancel_ev.set()
        res = self.disarm_hand()
        self.log("ERROR", "!!! 紧急停止 E-STOP 已触发：所有主动任务中止，电机力矩已释放 !!!")
        return res

    def disconnect_hand(self) -> None:
        self._hand_stop_ev.set()
        if self._hand_thread is not None and self._hand_thread.is_alive():
            self._hand_thread.join(timeout=2.5)
        self._hand_thread = None
        if self.hand_driver is not None:
            try:
                self.hand_driver.close()
            except Exception:
                pass
            self.hand_driver = None
        with self._lock:
            self.hand_driver_type = "disconnected"
            self.hand_info = {}
            self.hand_mode = "disconnected"

    def move_to_open_pose(self) -> dict[str, Any]:
        if self.hand_driver is None or self.hand_driver.mode != HandMode.ACTIVE:
            raise RuntimeError("请先点击「上电解锁 MIT」进入 ACTIVE 模式")
        open_q = (
            self.hand_spec.open_pose_rad
            if self.hand_spec.open_pose_rad is not None
            else np.zeros(self.hand_spec.dof)
        )
        with self._lock:
            dq = self.dq_0_rad.copy()
        self.hand_driver.smoothstep_to_cad(open_q, dq_0_rad=dq, duration_s=1.2)
        self.log("INFO", "已平滑回到安全张开位")
        return {"ok": True}

    def move_to_preset(self, pose_name: str, poses_lib: str | None = None, duration_s: float = 1.2) -> dict[str, Any]:
        if self.hand_driver is None or self.hand_driver.mode != HandMode.ACTIVE:
            raise RuntimeError("请先点击「上电解锁 MIT」进入 ACTIVE 模式")
        lib = load_pose_library(poses_lib or self.active_poses_name, self.hand_spec)
        target = next((p for p in lib if p.name == pose_name), None)
        if target is None:
            raise ValueError(f"未找到姿态 {pose_name!r}")
        with self._lock:
            dq = self.dq_0_rad.copy()
        self.hand_driver.smoothstep_to_cad(target.q_cad_rad, dq_0_rad=dq, duration_s=duration_s)
        self.log("INFO", f"已平滑移动至预设姿态: {pose_name}")
        return {"ok": True, "pose": pose_name}

    def move_joints_cad_deg(self, q_cad_deg: list[float], duration_s: float = 0.35) -> dict[str, Any]:
        q_rad = np.deg2rad(np.asarray(q_cad_deg, dtype=np.float64)).reshape(self.hand_spec.dof)
        if self.hand_driver is None:
            # Sim/offline preview mode: directly update virtual joint pose
            with self._lock:
                self.q_meas_raw_rad = q_rad - self.dq_0_rad
            self.rerender_current_frame()
            return {"ok": True, "mode": "virtual_preview"}
        if self.hand_driver.mode != HandMode.ACTIVE:
            raise RuntimeError("灵巧手处于 PASSIVE 只读模式；请先点击「上电解锁 MIT」")
        with self._lock:
            dq = self.dq_0_rad.copy()
        self.hand_driver.smoothstep_to_cad(q_rad, dq_0_rad=dq, duration_s=duration_s)
        return {"ok": True, "mode": "active"}

    # ------------------------------------------------------------------
    # Extrinsics / Zeros / Overlay Controls
    # ------------------------------------------------------------------
    def load_extrinsics_from_path(self, path: str) -> dict[str, Any]:
        T_bc = load_extrinsics_any(path)
        with self._lock:
            self.T_bc_orig = T_bc
            self.T_bc_base = SE3Transform(T_bc.R.copy(), T_bc.t.copy())
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()
        self.log("INFO", f"已加载外参: {path} (pos={np.round(T_bc.t, 4).tolist()})")
        return T_bc.to_dict()

    def load_zeros_from_path(self, path: str) -> dict[str, Any]:
        dq_rad, meta = load_joint_zeros_any(path, self.hand_spec)
        with self._lock:
            self.dq_0_rad = dq_rad.copy()
            self.dq_0_orig_rad = dq_rad.copy()
        self.rerender_current_frame()
        self.log("INFO", f"已加载关节零偏 dq_0: {path} (max |dq0|={np.max(np.abs(np.rad2deg(dq_rad))):.2f}°)")
        return {"max_abs_deg": float(np.max(np.abs(np.rad2deg(dq_rad)))), "meta": meta}

    def set_overlay_cfg(self, patch: dict[str, Any]) -> dict[str, bool]:
        with self._lock:
            for k, v in patch.items():
                if k in self.overlay_cfg:
                    self.overlay_cfg[k] = bool(v)
                elif k == "frame_mode" and v in ("hand", "camera"):
                    self.frame_mode = str(v)
        self.rerender_current_frame()
        return dict(self.overlay_cfg)

    def set_manual_delta(self, patch: dict[str, float]) -> dict[str, Any]:
        with self._lock:
            for k, v in patch.items():
                if k in self.manual_delta:
                    self.manual_delta[k] = float(v)
        self.rerender_current_frame()
        return {"delta": dict(self.manual_delta), "T_base_camera": self.current_T_bc().to_dict()}

    def commit_manual_delta(self) -> dict[str, Any]:
        T_cur = self.current_T_bc()
        with self._lock:
            self.T_bc_base = T_cur
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()
        self.log("INFO", "已将当前 6-DoF 微调结果固化为基准外参")
        return T_cur.to_dict()

    def reset_manual_delta(self) -> dict[str, Any]:
        with self._lock:
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()
        return self.current_T_bc().to_dict()

    def restore_orig_extrinsics(self) -> dict[str, Any]:
        with self._lock:
            self.T_bc_base = SE3Transform(self.T_bc_orig.R.copy(), self.T_bc_orig.t.copy())
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()
        self.log("INFO", "已恢复初始外参")
        return self.T_bc_base.to_dict()

    def tweak_joint_zero_deg(self, index: int, value_deg: float) -> dict[str, Any]:
        with self._lock:
            if not (0 <= index < self.hand_spec.dof):
                raise IndexError(f"Joint index {index} out of range")
            self.dq_0_rad[index] = float(np.deg2rad(value_deg))
        self.rerender_current_frame()
        return {"index": index, "dq_0_deg": round(float(value_deg), 3)}

    def save_snapshot(self) -> str:
        with self._lock:
            vis = None if self.latest_vis_bgr is None else self.latest_vis_bgr.copy()
        if vis is None:
            raise RuntimeError("暂无画面可保存")
        snap_dir = self.out_root / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        path = snap_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(path), vis)
        self.log("INFO", f"已保存高清叠加快照: {path}")
        return str(path)

    # ------------------------------------------------------------------
    # Multi-Pose Pool & Passive/Active Calibration Tasks
    # ------------------------------------------------------------------
    def add_current_to_pool(self) -> int:
        with self._lock:
            frame = self.latest_frame_ideal
            q_raw = self.q_meas_raw_rad.copy()
            if frame is None:
                raise RuntimeError("尚无相机图像，无法加入样本池")
            idx = len(self.pose_pool)
            self.pose_pool.append(
                PoseObservation(
                    name=f"pool_{idx:02d}",
                    split="train",
                    frame=frame,
                    q_meas_raw_rad=q_raw,
                )
            )
            n = len(self.pose_pool)
        self.log("INFO", f"已加入多姿态样本池（当前共 {n} 帧）")
        return n

    def clear_pool(self) -> int:
        with self._lock:
            self.pose_pool.clear()
        self.log("INFO", "已清空多姿态样本池")
        return 0

    def check_safety(self, poses_name: str, min_clearance_mm: float = 5.0) -> dict[str, Any]:
        poses = load_pose_library(poses_name, self.hand_spec)
        rep = self._safety.verify_sequence(
            [(p.name, p.q_cad_rad) for p in poses],
            min_finger_clearance_mm=min_clearance_mm,
        )
        out = {
            "poses": poses_name,
            "num_poses": len(poses),
            "passed": bool(rep.passed),
            "min_finger_clearance_mm": round(float(rep.min_finger_clearance_mm), 3),
            "worst_pair": rep.worst_pair,
            "issues": rep.issues[:10],
        }
        with self._lock:
            self.last_safety_report = out
            self.active_poses_name = poses_name
            self.presets = poses
        self.log(
            "INFO" if rep.passed else "ERROR",
            f"安全预检 [{poses_name}]: {'PASSED' if rep.passed else 'FAILED'} | 最小间隙={rep.min_finger_clearance_mm:.2f}mm ({rep.worst_pair})",
        )
        return out

    def _start_bg_task(self, kind: str, message: str, target_fn) -> None:
        with self._lock:
            if self.task.running:
                raise RuntimeError(f"后台任务 [{self.task.kind}] 正在运行，请等待完成或按急停取消")
            self._cancel_ev.clear()
            self.task = TaskStatus(
                running=True,
                kind=kind,
                message=message,
                progress=0.0,
                started_at=datetime.now().strftime("%H:%M:%S"),
            )

        def _worker() -> None:
            try:
                target_fn()
                with self._lock:
                    self.task.running = False
                    self.task.progress = 1.0
                    self.task.finished_at = datetime.now().strftime("%H:%M:%S")
            except Exception as exc:
                self.log("ERROR", f"任务 [{kind}] 失败: {exc}")
                traceback.print_exc()
                with self._lock:
                    self.task.running = False
                    self.task.error = str(exc)
                    self.task.message = f"失败: {exc}"
                    self.task.finished_at = datetime.now().strftime("%H:%M:%S")

        threading.Thread(target=_worker, name=f"host-task-{kind}", daemon=True).start()

    def _store_result(
        self,
        res: CalibrationResult,
        out_dir: Path,
        overlays: dict[str, Path],
        *,
        gate_spec: QualityGateSpec | None = None,
    ) -> None:
        paths = save_calibration_report(out_dir, res, self.hand_spec, overlay_paths=overlays)
        raw_dict = yaml.safe_load(paths["yaml"].read_text(encoding="utf-8"))
        gate = evaluate_quality_gates(
            res,
            gate_spec or QualityGateSpec(
                max_train_palm_med_px=1.5,
                max_train_fing_med_px=1.8,
                max_val_fing_med_px=2.0,
                max_cond_ext=400.0,
                max_radial_bias_px=0.4,
                max_under_observed_joints=0,
            ),
        )
        with self._lock:
            self.last_result = res
            self.last_result_dict = raw_dict
            self.last_overlays = {k: str(v) for k, v in overlays.items()}
            self.last_gate_eval = gate.to_dict()
            self.T_bc_base = SE3Transform(res.T_base_camera.R.copy(), res.T_base_camera.t.copy())
            self.dq_0_rad = res.dq_0_rad.copy()
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()

    def start_single_frame_irls(self) -> None:
        with self._lock:
            frame = self.latest_frame_ideal
            q_raw = self.q_meas_raw_rad.copy()
            T_init = self.current_T_bc()
            dq_init = self.dq_0_rad.copy()
        if frame is None:
            raise RuntimeError("尚无相机画面")

        def _job() -> None:
            self.log("INFO", "开始当前帧被动外参精修（0 电机运动）...")
            obs = [PoseObservation(name="live_single", split="train", frame=frame, q_meas_raw_rad=q_raw)]
            out_dir = self.out_root / f"single_irls_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            with HandEyeCalibrationSolver(self.hand_spec, frame.intrinsics) as slv:
                res = slv.solve(
                    obs,
                    T_base_camera_init=T_init,
                    dq_0_init_rad=dq_init,
                    mode=CalibrationMode.EXTRINSICS_ONLY,
                    config=SolverConfig(run_ablations=False, verbose=False),
                )
                rect_obs = slv.rectify_observations(obs)
                overlays = generate_before_after_grids(
                    slv.engine, rect_obs, out_dir, T_init, dq_init, res.T_base_camera, res.dq_0_rad
                )
            self._store_result(res, out_dir, overlays)
            tr = res.train_after
            msg = f"单帧精修完成 | palm={tr.get('palm_med_px', 0):.2f}px | fing={tr.get('fing_med_px', 0):.2f}px | Δpos={res.delta_ext_pos_mm:.2f}mm"
            self.log("INFO", msg)
            with self._lock:
                self.task.message = msg

        self._start_bg_task("single_irls", "单帧被动外参精修中...", _job)

    def start_pool_solve(
        self,
        *,
        mode: str = "extrinsics_only",
        use_depth: bool = False,
        global_init: bool = False,
        run_ablations: bool = False,
    ) -> None:
        with self._lock:
            obs = list(self.pose_pool) if self.pose_pool else list(self._offline_obs)
            T_init = None if global_init else self.current_T_bc()
            dq_init = self.dq_0_rad.copy()
        if not obs:
            raise RuntimeError("多姿态样本池为空（请先点击「加入样本池」或加载离线数据集）")

        def _job() -> None:
            self.log("INFO", f"开始多帧求解 ({len(obs)} 帧, mode={mode}, global_init={global_init})...")
            out_dir = self.out_root / f"pool_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            with HandEyeCalibrationSolver(self.hand_spec, obs[0].frame.intrinsics) as slv:
                res = slv.solve(
                    obs,
                    T_base_camera_init=T_init,
                    dq_0_init_rad=dq_init,
                    mode=CalibrationMode(mode),
                    config=SolverConfig(
                        use_depth_residuals=use_depth,
                        depth_weight=0.15 if use_depth else 0.0,
                        force_coarse_init=global_init,
                        run_ablations=run_ablations,
                        verbose=False,
                    ),
                )
                rect_obs = slv.rectify_observations(obs)
                T_ref = T_init if T_init is not None else res.T_base_camera
                overlays = generate_before_after_grids(
                    slv.engine, rect_obs, out_dir, T_ref, dq_init, res.T_base_camera, res.dq_0_rad
                )
            self._store_result(res, out_dir, overlays)
            tr = res.train_after
            msg = f"多帧求解完成 ({mode}) | palm={tr.get('palm_med_px', 0):.2f}px | fing={tr.get('fing_med_px', 0):.2f}px"
            self.log("INFO", msg)
            with self._lock:
                self.task.message = msg

        self._start_bg_task("pool_solve", f"多帧求解 ({mode}) 运行中...", _job)

    def start_active_capture_and_solve(
        self,
        *,
        poses_name: str,
        mode: str = "extrinsics_only",
        move_s: float = 1.1,
        settle_s: float = 0.55,
        avg_frames: int = 3,
        use_depth: bool = False,
        global_init: bool = False,
        run_ablations: bool = True,
        min_clearance_mm: float = 5.0,
    ) -> None:
        if self.camera is None:
            raise RuntimeError("请先连接相机")
        if self.hand_driver is None:
            raise RuntimeError("请先连接灵巧手")

        def _job() -> None:
            # 1. Offline collision safety preflight
            rep = self.check_safety(poses_name, min_clearance_mm=min_clearance_mm)
            if not rep["passed"]:
                raise RuntimeError(f"安全预检未通过: {rep['issues'][:2]}")

            poses = load_pose_library(poses_name, self.hand_spec)
            total_steps = len(poses) + 2
            with self._lock:
                self.task.step_total = total_steps
                self.task.message = "正在上电解锁 MIT..."
                dq_init = self.dq_0_rad.copy()
                T_init = None if global_init else self.current_T_bc()

            if self.hand_driver.mode != HandMode.ACTIVE:
                self.arm_hand()

            open_pose = (
                self.hand_spec.open_pose_rad
                if self.hand_spec.open_pose_rad is not None
                else np.zeros(self.hand_spec.dof)
            )
            obs_list: list[PoseObservation] = []
            session_dir = self.out_root / f"active_{self.camera_type}_{len(poses)}pose_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            try:
                self.hand_driver.smoothstep_to_cad(open_pose, dq_0_rad=dq_init, duration_s=1.2)
                time.sleep(0.25)

                for idx, pose in enumerate(poses):
                    if self._cancel_ev.is_set():
                        raise RuntimeError("任务已被用户急停中止")
                    with self._lock:
                        self.task.step_cur = idx + 1
                        self.task.progress = (idx + 1) / float(total_steps)
                        self.task.message = f"采集 [{idx + 1:02d}/{len(poses)}] {pose.name} [{pose.split}]"
                    self.log("INFO", f"主动采集 [{idx + 1:02d}/{len(poses)}] -> {pose.name}")
                    self.hand_driver.smoothstep_to_cad(pose.q_cad_rad, dq_0_rad=dq_init, duration_s=move_s)
                    time.sleep(settle_s)
                    self.hand_driver.wait_until_settled()
                    q_meas, q_std, max_curr = self.hand_driver.sample_averaged_raw_qpos(num_samples=10)
                    # Grab averaged frame safely under camera I/O lock (no race with live preview loop)
                    with self._cam_io_lock:
                        frame = self.camera.capture_averaged(num_frames=avg_frames, flush_frames=2)
                    obs_list.append(
                        PoseObservation(
                            name=pose.name,
                            split=pose.split,
                            frame=frame,
                            q_meas_raw_rad=q_meas,
                            q_cmd_cad_rad=pose.q_cad_rad,
                            meta={"q_std_deg": round(q_std, 4), "max_curr_a": round(max_curr, 4)},
                        )
                    )

                self.hand_driver.smoothstep_to_cad(open_pose, dq_0_rad=dq_init, duration_s=1.3)
                time.sleep(0.2)
            finally:
                # Always drop back to safe PASSIVE software_stop after capture
                self.disarm_hand()

            ds_path = save_dataset(
                session_dir, obs_list, self.hand_spec, camera_info=self.camera_info, hand_info=self.hand_info
            )
            self.log("INFO", f"采集完成，数据集已保存至: {ds_path}")

            with self._lock:
                self.pose_pool = list(obs_list)
                self.task.step_cur = len(poses) + 1
                self.task.progress = (len(poses) + 1) / float(total_steps)
                self.task.message = f"正在离线求解 ({mode})..."

            solve_dir = session_dir / f"solve_{mode}"
            with HandEyeCalibrationSolver(self.hand_spec, obs_list[0].frame.intrinsics) as slv:
                res = slv.solve(
                    obs_list,
                    T_base_camera_init=T_init,
                    dq_0_init_rad=dq_init,
                    mode=CalibrationMode(mode),
                    config=SolverConfig(
                        use_depth_residuals=use_depth,
                        depth_weight=0.15 if use_depth else 0.0,
                        force_coarse_init=global_init,
                        run_ablations=run_ablations,
                        verbose=False,
                    ),
                )
                rect_obs = slv.rectify_observations(obs_list)
                T_ref = T_init if T_init is not None else res.T_base_camera
                overlays = generate_before_after_grids(
                    slv.engine, rect_obs, solve_dir, T_ref, dq_init, res.T_base_camera, res.dq_0_rad
                )
            if self.hand_info.get("serial"):
                res.metadata["hand_serial"] = self.hand_info["serial"]
            self._store_result(res, solve_dir, overlays)
            tr = res.train_after
            va = res.val_after or {}
            msg = (
                f"主动闭环标定完成 | Train fing={tr.get('fing_med_px', 0):.2f}px | "
                f"Val fing={va.get('fing_med_px', 0):.2f}px | cond_ext={res.observability.full_ext_condition_number:.1f}"
            )
            self.log("INFO", msg)
            with self._lock:
                self.task.message = msg

        self._start_bg_task("active_loop", f"启动主动闭环 ({poses_name})...", _job)

    def start_pipeline_run(
        self,
        config_path_or_name: str,
        *,
        dry_run_export: bool = True,
        active_authorized: bool = False,
    ) -> None:
        def _job() -> None:
            pipe = CalibrationPipeline.from_yaml(config_path_or_name)
            errs = pipe.validate()
            if errs:
                raise ValueError("管线校验失败: " + "; ".join(errs))
            out_dir = self.out_root / f"pipeline_{pipe.spec.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.log("INFO", f"开始执行声明式管线 [{pipe.spec.name}] (dry_run_export={dry_run_export})...")
            rep = pipe.run(
                out_root=out_dir,
                active_authorized=active_authorized,
                dry_run_export=dry_run_export,
            )
            summary = yaml.safe_load(rep.summary_yaml.read_text(encoding="utf-8"))
            with self._lock:
                self.last_pipeline_summary = summary
                # Also surface the last calibration stage result in Diagnostics tab
                for st in reversed(pipe.spec.stages):
                    art = rep.stages.get(st.id)
                    if art and art.result is not None and art.report_yaml is not None:
                        self.last_result = art.result
                        self.last_result_dict = yaml.safe_load(art.report_yaml.read_text(encoding="utf-8"))
                        self.last_overlays = dict(art.overlays)
                        self.last_gate_eval = art.gate_eval.to_dict() if art.gate_eval else None
                        break
                self.task.message = f"管线 [{pipe.spec.name}] 执行完成 | passed={rep.passed}"
            self.log("INFO", f"管线 [{pipe.spec.name}] 完成 -> {rep.summary_yaml}")

        self._start_bg_task("pipeline", f"执行管线 {config_path_or_name}...", _job)

    # ------------------------------------------------------------------
    # Atomic Export & History Browser
    # ------------------------------------------------------------------
    def export_current(
        self,
        exporter_name: str,
        target_path: str,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            res = self.last_result
            if res is None:
                # Build synthetic CalibrationResult from current manual state so manual fine-tune can always be exported!
                T_cur = self.current_T_bc()
                dq_rad = self.dq_0_rad.copy()
                dq_deg = np.rad2deg(dq_rad)
                zero_obs = ObservabilityReport(
                    palm_ext_condition_number=0.0,
                    palm_ext_singular_values=[0.0] * 6,
                    full_ext_condition_number=0.0,
                    joint_schur_condition_number=0.0,
                    joint_effective_info=[0.0] * self.hand_spec.dof,
                    joint_ext_coupling_ratio=[0.0] * self.hand_spec.dof,
                    dq_0_std_deg=[0.0] * self.hand_spec.dof,
                    ext_std_pos_mm=[0.0, 0.0, 0.0],
                    ext_std_rot_deg=[0.0, 0.0, 0.0],
                    under_observed_joints=[],
                    sigma_px_mad=0.0,
                    corr_inflation_factor=1.0,
                )
                dp, dr = T_cur.delta_to(self.T_bc_orig)
                res = CalibrationResult(
                    mode=CalibrationMode.EXTRINSICS_ONLY,
                    T_base_camera=T_cur,
                    T_camera_base=T_cur.inverse(),
                    dq_0_rad=dq_rad,
                    dq_0_deg=dq_deg,
                    dq_0_std_deg=np.zeros_like(dq_deg),
                    dscale=np.zeros_like(dq_rad),
                    joint_names=self.hand_spec.canonical_joint_names,
                    delta_ext_pos_mm=dp,
                    delta_ext_rot_deg=dr,
                    train_before={},
                    train_after={},
                    val_before=None,
                    val_after=None,
                    observability=zero_obs,
                    metadata={"hand_serial": self.hand_info.get("serial", "unknown"), "source": "host_manual"},
                )
        tgt = Path(target_path).expanduser().resolve()
        bak = run_exporter(exporter_name, res, self.hand_spec, tgt, options or {})
        self.log("INFO", f"已原子导出 [{exporter_name}] -> {tgt} (备份: {bak})")
        return {"ok": True, "exporter": exporter_name, "target": str(tgt), "backup": str(bak) if bak else None}

    def list_historical_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        if not DEFAULT_RUNS_DIR.is_dir():
            return []
        found = sorted(
            DEFAULT_RUNS_DIR.rglob("calibration_result.yaml"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        items: list[dict[str, Any]] = []
        for p in found[:limit]:
            try:
                d = yaml.safe_load(p.read_text(encoding="utf-8"))
                tr = d.get("metrics", {}).get("train_after", {})
                va = d.get("metrics", {}).get("val_after") or {}
                items.append({
                    "path": str(p),
                    "rel_name": str(p.parent.relative_to(DEFAULT_RUNS_DIR)),
                    "calibrated_at": d.get("calibrated_at", ""),
                    "mode": d.get("mode", ""),
                    "hand": d.get("hand", {}).get("name", ""),
                    "train_fing_med": tr.get("fing_med_px"),
                    "val_fing_med": va.get("fing_med_px"),
                    "palm_med": tr.get("palm_med_px"),
                })
            except Exception:
                continue
        return items

    def load_historical_run(self, yaml_path: str) -> dict[str, Any]:
        p = Path(yaml_path).expanduser().resolve()
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        T_bc = SE3Transform(np.array(d["T_base_camera"]["rot_matrix"]), np.array(d["T_base_camera"]["pos_m"]))
        dq_rad = np.array(d["joint_zero_offsets_canonical"]["dq_0_rad"], dtype=np.float64)
        obs_d = d["observability"]
        obs_rep = ObservabilityReport(
            **{k: (float(v) if isinstance(v, (int, float)) else list(v)) for k, v in obs_d.items()}
        )
        res = CalibrationResult(
            mode=CalibrationMode(d["mode"]),
            T_base_camera=T_bc,
            T_camera_base=T_bc.inverse(),
            dq_0_rad=dq_rad,
            dq_0_deg=np.array(d["joint_zero_offsets_canonical"]["dq_0_deg"], dtype=np.float64),
            dq_0_std_deg=np.array(d["joint_zero_offsets_canonical"]["dq_0_std_deg"], dtype=np.float64),
            dscale=np.zeros_like(dq_rad),
            joint_names=tuple(d["joint_zero_offsets_canonical"]["joint_names"]),
            delta_ext_pos_mm=float(d["metrics"].get("delta_ext_pos_mm", 0.0)),
            delta_ext_rot_deg=float(d["metrics"].get("delta_ext_rot_deg", 0.0)),
            train_before=d["metrics"].get("train_before", {}),
            train_after=d["metrics"].get("train_after", {}),
            val_before=d["metrics"].get("val_before"),
            val_after=d["metrics"].get("val_after"),
            observability=obs_rep,
            metadata=d.get("metadata", {}),
        )
        overlays = {
            k: str(v) for k, v in (d.get("overlays") or {}).items() if v and Path(str(v)).is_file()
        }
        # Also detect sibling 24-pose grids if present
        for extra_name in ("24pose_dq0_effect_grid.png", "24pose_v12_vs_8pose_grid.png", "cross_val_grid.png"):
            cand = p.parent / extra_name
            if cand.is_file():
                overlays[extra_name.removesuffix(".png")] = str(cand)
        gate = evaluate_quality_gates(
            res,
            QualityGateSpec(
                max_train_palm_med_px=1.5,
                max_train_fing_med_px=1.8,
                max_val_fing_med_px=2.0,
                max_cond_ext=400.0,
                max_radial_bias_px=0.4,
                max_under_observed_joints=0,
            ),
        )
        with self._lock:
            self.last_result = res
            self.last_result_dict = d
            self.last_overlays = overlays
            self.last_gate_eval = gate.to_dict()
            self.T_bc_orig = T_bc
            self.T_bc_base = SE3Transform(T_bc.R.copy(), T_bc.t.copy())
            self.dq_0_rad = dq_rad.copy()
            self.dq_0_orig_rad = dq_rad.copy()
            self.manual_delta = {k: 0.0 for k in self.manual_delta}
        self.rerender_current_frame()
        self.log("INFO", f"已载入历史标定记录: {p.parent.name}")
        return {"ok": True, "path": str(p), "overlays": overlays}

    # ------------------------------------------------------------------
    # Catalog & Telemetry Snapshot
    # ------------------------------------------------------------------
    def get_catalog(self) -> dict[str, Any]:
        hands = sorted(p.stem for p in BUILTIN_HANDS_DIR.glob("*.yaml")) if BUILTIN_HANDS_DIR.is_dir() else []
        cameras_cfg = {p.stem: str(p) for p in sorted(BUILTIN_CAMERAS_DIR.glob("*.yaml"))} if BUILTIN_CAMERAS_DIR.is_dir() else {}
        poses = sorted(p.stem for p in BUILTIN_POSES_DIR.glob("*.yaml")) if BUILTIN_POSES_DIR.is_dir() else []
        pipelines = sorted(p.stem for p in BUILTIN_PIPELINES_DIR.glob("*.yaml")) if BUILTIN_PIPELINES_DIR.is_dir() else []
        datasets = (
            [str(p) for p in sorted(DEFAULT_RUNS_DIR.rglob("dataset.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:15]]
            if DEFAULT_RUNS_DIR.is_dir()
            else []
        )
        return {
            "hands": hands,
            "camera_configs": cameras_cfg,
            "poses": poses,
            "pipelines": pipelines,
            "plugins": list_plugins(),
            "recent_datasets": datasets,
            "recent_runs": self.list_historical_runs(),
            "default_paths": {
                "d405_extrinsics_json": str(self.out_root / "d405_extrinsics.json"),
                "revo3_joint_zeros_yaml": str(self.out_root / "revo3_joint_zeros.yaml"),
                "calibrated_mjcf_xml": str(self.out_root / f"{self.hand_spec.name}_calibrated.xml"),
                "standard_report_dir": str(self.out_root / "exported_report"),
            },
        }

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            T_cur = self.current_T_bc()
            q_meas_deg = np.rad2deg(self.q_meas_raw_rad)
            dq_deg = np.rad2deg(self.dq_0_rad)
            q_true_deg = q_meas_deg + dq_deg
            joints = []
            j_limits = self.hand_spec.cad_limits_deg
            name_to_idx = {jn: i for i, jn in enumerate(self.hand_spec.canonical_joint_names)}
            for i, jn in enumerate(self.hand_spec.canonical_joint_names):
                lo, hi = (
                    (float(j_limits[i, 0]), float(j_limits[i, 1]))
                    if j_limits is not None and len(j_limits) > i
                    else (-45.0, 95.0)
                )
                joints.append({
                    "index": i,
                    "name": jn,
                    "q_meas_deg": round(float(q_meas_deg[i]), 2),
                    "dq_0_deg": round(float(dq_deg[i]), 2),
                    "q_true_deg": round(float(q_true_deg[i]), 2),
                    "effort_a": round(float(self.effort_a[i]), 3),
                    "min_deg": round(lo, 1),
                    "max_deg": round(hi, 1),
                })

            return {
                "hand": {
                    "name": self.hand_spec.name,
                    "side": self.hand_spec.side,
                    "dof": self.hand_spec.dof,
                    "driver": self.hand_driver_type,
                    "mode": self.hand_mode,
                    "info": self.hand_info,
                    "finger_groups": [
                        {"name": g_name, "joint_indices": [name_to_idx[jn] for jn in g_jnames if jn in name_to_idx]}
                        for g_name, g_jnames in self.hand_spec.finger_groups
                    ],
                },
                "camera": {
                    "type": self.camera_type,
                    "fps": round(float(self.cam_fps), 1),
                    "info": self.camera_info,
                    "has_frame": self.latest_jpeg is not None,
                    "frame_seq": self.latest_frame_seq,
                    "offline": {
                        "active": self.camera_type == "offline",
                        "index": self._offline_idx,
                        "total": len(self._offline_obs),
                        "pose_name": self._offline_obs[self._offline_idx].name if self._offline_obs else "",
                        "dataset": self._offline_dataset_path,
                    },
                },
                "overlay": dict(self.overlay_cfg),
                "frame_mode": self.frame_mode,
                "manual_delta": dict(self.manual_delta),
                "T_base_camera": T_cur.to_dict(),
                "joints": joints,
                "pool_size": len(self.pose_pool),
                "presets": [
                    {"name": p.name, "split": p.split, "description": p.description}
                    for p in self.presets
                ],
                "active_poses_name": self.active_poses_name,
                "task": self.task.to_dict(),
                "last_safety": self.last_safety_report,
                "last_result": self.last_result_dict,
                "last_overlays": dict(self.last_overlays),
                "last_gates": self.last_gate_eval,
                "last_pipeline": self.last_pipeline_summary,
                "logs": list(self._logs)[-80:],
            }

    def close(self) -> None:
        self._shutdown_ev.set()
        self._cancel_ev.set()
        self.disconnect_hand()
        self.disconnect_camera()
        eng = getattr(self._overlay_tls, "engine", None)
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
            self._overlay_tls.engine = None
