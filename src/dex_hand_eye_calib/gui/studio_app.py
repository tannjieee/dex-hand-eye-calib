"""Unified Interactive Hand-Eye Extrinsics & Joint-Zero Calibration Studio (Tkinter + MuJoCo EGL).

Boots strictly in PASSIVE read-only mode (0 motor commands). Provides:
  - Real-time 30 FPS CAD silhouette, material seam, palm anchor, and pivot axes overlay
  - Tab 1: 1-click passive single-frame IRLS, passive multi-pose pool IRLS, and 6-DoF sub-mm/0.02deg sliders
  - Tab 2: N-DoF joint sliders & preset inspection (explicit Arm button + permanent Esc Emergency Stop)
"""
from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path
import signal
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image, ImageTk
from scipy.spatial.transform import Rotation

from dex_hand_eye_calib.core.pinhole import IdealPinholeRectifier, apply_manual_delta_to_T_bc
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.solver import HandEyeCalibrationSolver
from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    FrameBundle,
    PoseObservation,
    SE3Transform,
    SolverConfig,
)
from dex_hand_eye_calib.drivers.camera_base import CameraSource
from dex_hand_eye_calib.drivers.hand_base import HandMode, HandRobotDriver
from dex_hand_eye_calib.io.report import render_overlay_bgr, save_calibration_report
from dex_hand_eye_calib.models.hand_spec import HandModelSpec
from dex_hand_eye_calib.models.pose_planner import CalibrationPose
from dex_hand_eye_calib.models.safety import HandSafetyChecker

BG = "#0b131b"
PANEL = "#12202c"
CARD = "#182b3a"
BORDER = "#274357"
FG = "#edf5f8"
MUTED = "#90aebf"
CYAN = "#22d3ee"
GREEN = "#10b981"
AMBER = "#f59e0b"
RED = "#dc2626"
BLUE = "#2563eb"


class CalibrationStudioApp:
    """Hardware-agnostic interactive calibration & visual verification desktop studio."""

    def __init__(
        self,
        hand_spec: HandModelSpec,
        camera: CameraSource,
        *,
        hand_driver: HandRobotDriver | None = None,
        T_bc_init: SE3Transform | None = None,
        dq_0_rad: np.ndarray | None = None,
        presets: list[CalibrationPose] | None = None,
        out_dir: Path | None = None,
    ) -> None:
        self.hand_spec = hand_spec
        self.camera = camera
        self.hand_driver = hand_driver
        self.presets = presets or []
        self.out_dir = (out_dir or Path.cwd() / "calib_studio_exports").resolve()

        self.T_bc_orig = (T_bc_init or SE3Transform.identity())
        self.T_bc_base = SE3Transform(self.T_bc_orig.R.copy(), self.T_bc_orig.t.copy())
        self.dq_0_rad = (
            np.zeros(hand_spec.dof, dtype=np.float64)
            if dq_0_rad is None
            else np.asarray(dq_0_rad, dtype=np.float64).reshape(hand_spec.dof).copy()
        )

        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._rectifier: IdealPinholeRectifier | None = None
        self._engine: MuJoCoContourEngine | None = None
        self._safety = HandSafetyChecker(hand_spec, collision_margin_m=0.003)

        self.latest_frame_ideal: FrameBundle | None = None
        self.q_meas_raw_rad = (
            hand_spec.open_pose_rad.copy()
            if hand_spec.open_pose_rad is not None
            else np.zeros(hand_spec.dof, dtype=np.float64)
        )
        self.target_cad_rad = self.q_meas_raw_rad + self.dq_0_rad
        self.cam_fps = 0.0
        self.busy_solving = False
        self.pose_pool: list[PoseObservation] = []
        self.last_result = None
        self.status_msg = "启动中 · 默认只读安全待机（电机未上电）"
        self.status_color = CYAN
        self._last_vis_bgr: np.ndarray | None = None
        self._photo: ImageTk.PhotoImage | None = None

        self.root = tk.Tk()
        self.root.title(f"Hand-Eye & Joint-Zero Calibration Studio · {hand_spec.name}")
        self.root.configure(bg=BG)
        self.root.geometry("1460x880")
        self.root.minsize(1160, 720)

        fams = set(tkfont.families())
        self.font_ui = next((f for f in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Sans") if f in fams), "Sans")
        self.font_mono = next((f for f in ("DejaVu Sans Mono", "Monospace") if f in fams), self.font_ui)

        self.use_zero_var = tk.BooleanVar(value=True)
        self.show_ref_var = tk.BooleanVar(value=True)
        self.show_seams_var = tk.BooleanVar(value=True)
        self.show_blend_var = tk.BooleanVar(value=False)
        self.show_axes_var = tk.BooleanVar(value=True)
        self.frame_mode_var = tk.StringVar(value="hand")

        self.ext_vars: dict[str, tk.DoubleVar] = {
            k: tk.DoubleVar(value=0.0) for k in ("dx", "dy", "dz", "rx", "ry", "rz")
        }
        self.joint_vars: list[tk.DoubleVar] = [tk.DoubleVar(value=0.0) for _ in range(hand_spec.dof)]
        self.metrics_var = tk.StringVar(value="等待首帧相机画面…")
        self.matrix_var = tk.StringVar(value="")
        self.pool_var = tk.StringVar(value="多姿态样本池：0 帧")
        self.hand_mode_var = tk.StringVar(value="灵巧手状态：PASSIVE 只读安全待机")

        self._build_ui()
        self.root.bind("<Escape>", lambda _e: self._on_estop())
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        threading.Thread(target=self._camera_loop, name="studio-cam", daemon=True).start()
        if self.hand_driver is not None:
            threading.Thread(target=self._hand_loop, name="studio-hand", daemon=True).start()
        self.root.after(40, self._ui_tick)

    def _build_ui(self) -> None:
        f = self.font_ui
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Studio.TNotebook", background=PANEL, borderwidth=0)
        style.configure("Studio.TNotebook.Tab", font=(f, 10, "bold"), padding=(12, 6), background="#162836", foreground=MUTED)
        style.map("Studio.TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", FG)])

        hdr = tk.Frame(self.root, bg="#081017", padx=14, pady=8)
        hdr.pack(fill="x")
        tk.Label(hdr, text=f"Dex Hand-Eye & Joint-Zero Calibration Studio · {self.hand_spec.name}", font=(f, 13, "bold"), bg="#081017", fg=FG).pack(side="left")
        tk.Label(
            hdr,
            text=f"{self.hand_spec.dof}-DoF | max |dq0| = {np.max(np.abs(np.rad2deg(self.dq_0_rad))):.2f} deg",
            font=(f, 9, "bold"), bg="#0f3d38", fg="#6ee7b7", padx=10, pady=3,
        ).pack(side="right")

        body = tk.Frame(self.root, bg=BG, padx=10, pady=8)
        body.pack(fill="both", expand=True)

        # Left viewport
        left = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        tbar = tk.Frame(left, bg="#0e1b26", padx=8, pady=5)
        tbar.pack(fill="x")
        for txt, var in (
            ("启用零偏 Δq₀", self.use_zero_var),
            ("红线对比初值", self.show_ref_var),
            ("材质接缝", self.show_seams_var),
            ("3D半透明", self.show_blend_var),
            ("掌心轴", self.show_axes_var),
        ):
            tk.Checkbutton(
                tbar, text=txt, variable=var, bg="#0e1b26", fg=FG, selectcolor="#1e3a4c",
                activebackground="#0e1b26", activeforeground=CYAN, font=(f, 9),
            ).pack(side="left", padx=4)
        tk.Button(
            tbar, text="保存快照", command=self._save_snapshot,
            bg="#1f3a4d", fg=FG, relief="flat", padx=8, pady=3, font=(f, 9, "bold"),
        ).pack(side="right")

        self.canvas = tk.Canvas(left, bg="#050a0f", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=4)
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")

        foot = tk.Frame(left, bg="#0e1b26", padx=12, pady=6)
        foot.pack(fill="x")
        self.status_lbl = tk.Label(foot, text=self.status_msg, font=(f, 9, "bold"), bg="#0e1b26", fg=CYAN, anchor="w")
        self.status_lbl.pack(fill="x")
        tk.Label(foot, textvariable=self.metrics_var, font=(f, 9), bg="#0e1b26", fg="#cbd5e1", anchor="w").pack(fill="x")

        # Right column
        right = tk.Frame(body, bg=PANEL, width=470, highlightthickness=1, highlightbackground=BORDER)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        stop_bar = tk.Frame(right, bg=PANEL, padx=10, pady=8)
        stop_bar.pack(side="bottom", fill="x")
        tk.Button(
            stop_bar, text="■ 急停电机并恢复只读安全模式 (Esc)", command=self._on_estop,
            bg=RED, fg="white", activebackground="#b91c1c", relief="flat", pady=7, font=(f, 10, "bold"),
        ).pack(fill="x")

        nb = ttk.Notebook(right, style="Studio.TNotebook")
        nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        tab_ext = tk.Frame(nb, bg=CARD, padx=10, pady=8)
        tab_jnt = tk.Frame(nb, bg=CARD, padx=10, pady=8)
        nb.add(tab_ext, text="外参精修与微调")
        nb.add(tab_jnt, text="关节零位与预设")

        # Tab 1: Extrinsics IRLS & 6-DoF sliders
        tk.Label(tab_ext, text="1. 轮廓法向 IRLS 自动精修", font=(f, 10, "bold"), bg=CARD, fg=CYAN, anchor="w").pack(fill="x")
        tk.Button(
            tab_ext, text="当前帧一键精修外参（被动不动电机）", command=self._run_single_irls,
            bg="#0d9488", fg="white", relief="flat", pady=6, font=(f, 10, "bold"),
        ).pack(fill="x", pady=(4, 4))

        prow = tk.Frame(tab_ext, bg=CARD)
        prow.pack(fill="x", pady=(0, 3))
        tk.Button(prow, text="+ 加入样本池", command=self._add_to_pool, bg="#1e3a5f", fg=FG, relief="flat", padx=6, pady=4, font=(f, 9, "bold")).pack(side="left", expand=True, fill="x", padx=(0, 3))
        tk.Button(prow, text="多帧精修外参", command=lambda: self._run_pool_solve(CalibrationMode.EXTRINSICS_ONLY), bg=BLUE, fg="white", relief="flat", padx=6, pady=4, font=(f, 9, "bold")).pack(side="left", expand=True, fill="x", padx=3)
        tk.Button(prow, text="多帧联合(外参+零偏)", command=lambda: self._run_pool_solve(CalibrationMode.JOINT_FULL), bg="#7c3aed", fg="white", relief="flat", padx=6, pady=4, font=(f, 9, "bold")).pack(side="left", expand=True, fill="x", padx=3)
        tk.Button(prow, text="清空", command=self._clear_pool, bg="#334155", fg=FG, relief="flat", padx=6, pady=4, font=(f, 9)).pack(side="left")
        tk.Label(tab_ext, textvariable=self.pool_var, font=(f, 8), bg=CARD, fg=MUTED, anchor="w").pack(fill="x")

        tk.Frame(tab_ext, bg=BORDER, height=1).pack(fill="x", pady=7)
        hdr_s = tk.Frame(tab_ext, bg=CARD)
        hdr_s.pack(fill="x")
        tk.Label(hdr_s, text="2. 6-DoF 掌心枢轴微调滑块", font=(f, 10, "bold"), bg=CARD, fg=CYAN).pack(side="left")
        tk.Button(hdr_s, text="归零", command=self._reset_ext_sliders, bg="#283c4f", fg=FG, relief="flat", padx=7, pady=2, font=(f, 8)).pack(side="right")

        frow = tk.Frame(tab_ext, bg=CARD)
        frow.pack(fill="x", pady=3)
        for lbl, val in (("手掌系", "hand"), ("相机系", "camera")):
            tk.Radiobutton(
                frow, text=lbl, variable=self.frame_mode_var, value=val, command=self._update_matrix_label,
                bg=CARD, fg=FG, selectcolor="#0f293a", activebackground=CARD, font=(f, 9),
            ).pack(side="left", padx=6)

        specs = [
            ("dx", "ΔX (mm)", -15.0, 15.0, 0.05, 0.2),
            ("dy", "ΔY (mm)", -15.0, 15.0, 0.05, 0.2),
            ("dz", "ΔZ (mm)", -15.0, 15.0, 0.05, 0.2),
            ("rx", "ΔRx (°)", -6.0, 6.0, 0.02, 0.1),
            ("ry", "ΔRy (°)", -6.0, 6.0, 0.02, 0.1),
            ("rz", "ΔRz (°)", -6.0, 6.0, 0.02, 0.1),
        ]
        for key, lbl, lo, hi, res, step in specs:
            row = tk.Frame(tab_ext, bg=CARD)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=lbl, width=9, anchor="w", font=(f, 9), bg=CARD, fg=FG).pack(side="left")
            tk.Button(row, text="−", width=2, command=lambda k=key, s=-step: self._nudge_ext(k, s), bg="#24384a", fg=FG, relief="flat").pack(side="left", padx=1)
            tk.Scale(
                row, variable=self.ext_vars[key], from_=lo, to=hi, resolution=res, orient="horizontal",
                showvalue=False, bg=CARD, fg=FG, troughcolor="#0d1a24", highlightthickness=0,
                command=lambda _v: self._update_matrix_label(),
            ).pack(side="left", fill="x", expand=True, padx=3)
            tk.Button(row, text="+", width=2, command=lambda k=key, s=step: self._nudge_ext(k, s), bg="#24384a", fg=FG, relief="flat").pack(side="left", padx=1)
            tk.Label(row, textvariable=self.ext_vars[key], width=6, anchor="e", font=(self.font_mono, 9, "bold"), bg=CARD, fg=CYAN).pack(side="right")

        tk.Frame(tab_ext, bg=BORDER, height=1).pack(fill="x", pady=7)
        tk.Label(tab_ext, textvariable=self.matrix_var, font=(self.font_mono, 8), bg="#0e1b26", fg="#a7f3d0", justify="left", anchor="w", padx=8, pady=5).pack(fill="x", pady=(0, 6))
        tk.Button(tab_ext, text="导出标准化标定结果 (YAML/JSON)", command=self._export_result, bg=GREEN, fg="#042f2e", relief="flat", pady=7, font=(f, 10, "bold")).pack(fill="x", pady=(0, 4))
        tk.Button(tab_ext, text="测算当前帧逐指轮廓误差", command=self._eval_current_async, bg="#263d4f", fg=FG, relief="flat", pady=4, font=(f, 9, "bold")).pack(fill="x")

        # Tab 2: Hand status, presets & joint inspector
        tk.Label(tab_jnt, textvariable=self.hand_mode_var, font=(f, 9, "bold"), bg=CARD, fg=AMBER, anchor="w").pack(fill="x", pady=(0, 6))
        if self.presets:
            tk.Label(tab_jnt, text="预设验证姿态（仅预览或在 ACTIVE 模式下平滑切换）：", font=(f, 9), bg=CARD, fg=FG, anchor="w").pack(fill="x")
            gf = tk.Frame(tab_jnt, bg=CARD)
            gf.pack(fill="x", pady=(4, 8))
            gf.columnconfigure(0, weight=1)
            gf.columnconfigure(1, weight=1)
            for idx, pose in enumerate(self.presets[:8]):
                r, c = divmod(idx, 2)
                tk.Button(
                    gf, text=pose.name, command=lambda p=pose: self._select_preset(p),
                    bg="#21384a", fg=FG, relief="flat", pady=4, font=(f, 8),
                ).grid(row=r, column=c, sticky="ew", padx=2, pady=2)

        # Scrollable joint list showing dq_0 values
        jframe = tk.Frame(tab_jnt, bg="#0e1b26", padx=6, pady=6)
        jframe.pack(fill="both", expand=True)
        self.joint_info_txt = tk.Text(jframe, bg="#0e1b26", fg="#cbd5e1", font=(self.font_mono, 8), relief="flat", height=24)
        self.joint_info_txt.pack(fill="both", expand=True)
        self._update_matrix_label()

    def current_T_bc(self) -> SE3Transform:
        d_mm = (self.ext_vars["dx"].get(), self.ext_vars["dy"].get(), self.ext_vars["dz"].get())
        d_rpy = (self.ext_vars["rx"].get(), self.ext_vars["ry"].get(), self.ext_vars["rz"].get())
        if all(abs(v) < 1e-9 for v in (*d_mm, *d_rpy)):
            return self.T_bc_base
        return apply_manual_delta_to_T_bc(
            self.T_bc_base, pivot_base=self.hand_spec.palm_pivot_base_m,
            delta_mm=d_mm, delta_rpy_deg=d_rpy, frame=self.frame_mode_var.get(),
        )

    def _nudge_ext(self, key: str, delta: float) -> None:
        lo, hi = (-15.0, 15.0) if key.startswith("d") else (-6.0, 6.0)
        self.ext_vars[key].set(max(lo, min(hi, round(self.ext_vars[key].get() + delta, 3))))
        self._update_matrix_label()

    def _reset_ext_sliders(self) -> None:
        for v in self.ext_vars.values():
            v.set(0.0)
        self._update_matrix_label()

    def _update_matrix_label(self) -> None:
        T_bc = self.current_T_bc()
        dpos, drot = T_bc.delta_to(self.T_bc_orig)
        rpy = T_bc.euler_xyz_deg()
        self.matrix_var.set(
            f"T_base_cam t [mm]: [{T_bc.t[0]*1000:+7.2f}, {T_bc.t[1]*1000:+7.2f}, {T_bc.t[2]*1000:+7.2f}]\n"
            f"Euler XYZ [deg]  : [{rpy[0]:+7.2f}, {rpy[1]:+7.2f}, {rpy[2]:+7.2f}]\n"
            f"Delta vs init    : {dpos:.2f} mm | {drot:.3f} deg"
        )

    def _set_status(self, msg: str, col: str = CYAN) -> None:
        self.status_msg = msg
        self.status_color = col

    def _camera_loop(self) -> None:
        t_prev = time.monotonic()
        try:
            self.camera.open()
            self._rectifier = IdealPinholeRectifier(self.camera.intrinsics)
            self._set_status("相机已就绪 · PASSIVE 只读预览中", GREEN)
            while not self._stop_ev.is_set():
                fr = self.camera.read_frame(timeout_ms=1000)
                if fr is None:
                    continue
                fr_id = self._rectifier.rectify_frame(fr)
                now = time.monotonic()
                dt = max(1e-3, now - t_prev)
                t_prev = now
                with self._lock:
                    self.latest_frame_ideal = fr_id
                    self.cam_fps = 0.85 * self.cam_fps + 0.15 * (1.0 / dt)
        except Exception as exc:
            self._set_status(f"相机连接异常：{exc}", RED)
        finally:
            try:
                self.camera.close()
            except Exception:
                pass

    def _hand_loop(self) -> None:
        assert self.hand_driver is not None
        try:
            info = self.hand_driver.connect(active=False)
            self.hand_mode_var.set(f"灵巧手已连接 (PASSIVE 只读) · {info.get('serial', '')}")
            while not self._stop_ev.is_set():
                tel = self.hand_driver.read_raw_telemetry()
                with self._lock:
                    self.q_meas_raw_rad = tel.q_meas_raw_rad.copy()
                time.sleep(0.04)
        except Exception as exc:
            self.hand_mode_var.set(f"灵巧手只读连接提示：{exc}")
        finally:
            try:
                self.hand_driver.close()
            except Exception:
                pass

    def _on_estop(self) -> None:
        if self.hand_driver is not None:
            self.hand_driver.estop()
        self._set_status("已执行急停保护并保持 PASSIVE 只读状态", AMBER)

    def _select_preset(self, pose: CalibrationPose) -> None:
        with self._lock:
            if self.hand_driver is None or self.hand_driver.mode != HandMode.ACTIVE:
                self.q_meas_raw_rad = pose.q_cad_rad - self.dq_0_rad
                self._set_status(f"离线/只读预览姿态：{pose.name}", CYAN)

    def _add_to_pool(self) -> None:
        with self._lock:
            if self.latest_frame_ideal is None:
                return
            idx = len(self.pose_pool) + 1
            self.pose_pool.append(
                PoseObservation(
                    name=f"sample_{idx:02d}",
                    frame=self.latest_frame_ideal,
                    q_meas_raw_rad=self.q_meas_raw_rad.copy(),
                )
            )
            n = len(self.pose_pool)
        self.pool_var.set(f"多姿态样本池：{n} 帧")
        self._set_status(f"已采入第 {n} 帧姿态样本", CYAN)

    def _clear_pool(self) -> None:
        with self._lock:
            self.pose_pool.clear()
        self.pool_var.set("多姿态样本池：0 帧")

    def _run_single_irls(self) -> None:
        if self.busy_solving:
            return
        with self._lock:
            if self.latest_frame_ideal is None:
                return
            obs = PoseObservation(name="single", frame=self.latest_frame_ideal, q_meas_raw_rad=self.q_meas_raw_rad.copy())
            T_start = self.current_T_bc()
        self._launch_solve([obs], T_start, CalibrationMode.EXTRINSICS_ONLY)

    def _run_pool_solve(self, mode: CalibrationMode) -> None:
        if self.busy_solving:
            return
        with self._lock:
            if not self.pose_pool:
                self._set_status("样本池为空，请先采入至少 1 帧", AMBER)
                return
            obs_list = list(self.pose_pool)
            T_start = self.current_T_bc()
        self._launch_solve(obs_list, T_start, mode)

    def _launch_solve(self, obs_list: list[PoseObservation], T_start: SE3Transform, mode: CalibrationMode) -> None:
        self.busy_solving = True
        self._set_status(f"正在运行 {mode.value} ({len(obs_list)} 帧) IRLS 精修…", AMBER)

        def _job() -> None:
            try:
                cfg = SolverConfig(verbose=False, run_ablations=False)
                with HandEyeCalibrationSolver(self.hand_spec, obs_list[0].frame.intrinsics) as slv:
                    res = slv.solve(
                        obs_list, T_base_camera_init=T_start, dq_0_init_rad=self.dq_0_rad, mode=mode, config=cfg
                    )
                self.T_bc_base = res.T_base_camera
                if mode != CalibrationMode.EXTRINSICS_ONLY:
                    self.dq_0_rad = res.dq_0_rad.copy()
                self.last_result = res
                self.root.after(0, self._reset_ext_sliders)
                self._set_status(
                    f"精修完成！五指中位 {res.train_before['fing_med_px']:.2f}→{res.train_after['fing_med_px']:.2f} px · "
                    f"掌垫 {res.train_after['palm_med_px']:.2f} px",
                    GREEN,
                )
            except Exception as exc:
                self._set_status(f"求解失败：{exc}", RED)
            finally:
                self.busy_solving = False

        threading.Thread(target=_job, daemon=True).start()

    def _eval_current_async(self) -> None:
        if self.busy_solving:
            return
        with self._lock:
            if self.latest_frame_ideal is None:
                return
            obs = PoseObservation(name="eval", frame=self.latest_frame_ideal, q_meas_raw_rad=self.q_meas_raw_rad.copy())
            T_cur = self.current_T_bc()
            dq = self.dq_0_rad if self.use_zero_var.get() else np.zeros(self.hand_spec.dof)

        def _job() -> None:
            with HandEyeCalibrationSolver(self.hand_spec, obs.frame.intrinsics) as slv:
                ev = slv.evaluate([obs], T_cur, dq)
            pf = ev["per_finger"]
            parts = " · ".join(f"{k}:{v['med_px']:.2f}" for k, v in pf.items())
            self.metrics_var.set(f"轮廓法向残差：掌垫 {ev['palm_med_px']:.2f} px | 五指 {ev['fing_med_px']:.2f} px ({parts})")

        threading.Thread(target=_job, daemon=True).start()

    def _export_result(self) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.out_dir / f"studio_export_{ts}"
        if self.last_result is not None:
            paths = save_calibration_report(out, self.last_result, self.hand_spec)
            self._set_status(f"已导出完整报告至 {paths['yaml']}", GREEN)
        else:
            out.mkdir(parents=True, exist_ok=True)
            p = out / "extrinsics_manual.json"
            T_bc = self.current_T_bc()
            p.write_text(
                f"{{\n  \"T_base_camera\": {T_bc.to_dict()}\n}}\n",
                encoding="utf-8",
            )
            self._set_status(f"已导出手动微调外参至 {p}", GREEN)

    def _save_snapshot(self) -> None:
        if self._last_vis_bgr is None:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(p), self._last_vis_bgr)
        self._set_status(f"已保存叠图快照：{p.name}", GREEN)

    def _ui_tick(self) -> None:
        if self._stop_ev.is_set():
            return
        self.status_lbl.configure(text=self.status_msg, fg=self.status_color)

        with self._lock:
            fr = self.latest_frame_ideal
            q_m = self.q_meas_raw_rad.copy()
            fps = self.cam_fps

        if fr is not None:
            if self._engine is None:
                self._engine = MuJoCoContourEngine(self.hand_spec, fr.intrinsics, enable_rgb=True)
            T_cur = self.current_T_bc()
            vis_bgr = render_overlay_bgr(
                self._engine, fr, q_m, self.dq_0_rad, T_cur,
                T_bc_ref=self.T_bc_orig if self.show_ref_var.get() else None,
                use_zero_corr=self.use_zero_var.get(),
                show_seams=self.show_seams_var.get(),
                show_3d_blend=self.show_blend_var.get(),
                show_axes=self.show_axes_var.get(),
                crop_xywh=fr.intrinsics.crop_xywh,
            )
            cv2.putText(
                vis_bgr, f"{fps:.1f} FPS | Cyan=Current  Green=PalmPad  Red=Init",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 250, 255), 1, cv2.LINE_AA,
            )
            self._last_vis_bgr = vis_bgr

            cw = max(320, self.canvas.winfo_width())
            ch = max(240, self.canvas.winfo_height())
            fh, fw = vis_bgr.shape[:2]
            scale = min(cw / fw, ch / fh)
            rw, rh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
            ox, oy = (cw - rw) // 2, (ch - rh) // 2
            pil_img = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)).resize((rw, rh), Image.Resampling.BILINEAR)
            self._photo = ImageTk.PhotoImage(pil_img)
            self.canvas.itemconfigure(self.canvas_img_id, image=self._photo)
            self.canvas.coords(self.canvas_img_id, ox, oy)

            # Refresh joint readout panel
            q_raw_d = np.rad2deg(q_m)
            dq_d = np.rad2deg(self.dq_0_rad)
            q_cad_d = q_raw_d + (dq_d if self.use_zero_var.get() else 0.0)
            lines = [f"{'Joint':24s} {'Raw':>6s} {'CAD':>6s} {'dq0':>6s}"]
            for j, jn in enumerate(self.hand_spec.canonical_joint_names):
                short = jn.replace("right_", "").replace("left_", "").replace("_joint", "")
                lines.append(f"{short:24s} {q_raw_d[j]:+6.1f} {q_cad_d[j]:+6.1f} {dq_d[j]:+6.2f}")
            self.joint_info_txt.delete("1.0", "end")
            self.joint_info_txt.insert("1.0", "\n".join(lines))

        self.root.after(33, self._ui_tick)

    def run(self) -> None:
        def _sig(_s, _f) -> None:
            self.root.after(0, self.close)

        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)
        self.root.mainloop()

    def close(self) -> None:
        self._stop_ev.set()
        if self.hand_driver is not None:
            self.hand_driver.estop()
        time.sleep(0.15)
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        try:
            self.root.destroy()
        except Exception:
            pass
