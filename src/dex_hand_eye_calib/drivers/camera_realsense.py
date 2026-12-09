"""Intel RealSense RGB-D camera driver (D405 / D435i) with validated RGB-to-Depth optical alignment."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle
from dex_hand_eye_calib.drivers.camera_base import CameraSource


def _project_rs_color(points: np.ndarray, intr: CameraIntrinsics) -> np.ndarray:
    x = points[..., 0] / points[..., 2]
    y = points[..., 1] / points[..., 2]
    if intr.distortion_model.split(".")[-1] == "inverse_brown_conrady":
        k1, k2, p1, p2, k3 = intr.dist_array()
        r2 = x * x + y * y
        factor = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x = x * factor
        y = y * factor
        x, y = (
            x + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y),
        )
    elif max(abs(c) for c in intr.dist_coeffs) > 1e-8:
        # Standard Brown-Conrady forward distortion
        k1, k2, p1, p2, k3 = intr.dist_array()
        r2 = x * x + y * y
        factor = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = (
            x * factor + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * factor + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y),
        )
    return np.stack((x * intr.fx + intr.cx, y * intr.fy + intr.cy), axis=-1)


class _FastFixedPlaneRectifier:
    """Fast LUT color-to-depth rectifier validated for sub-pixel parallax (ideal for D405)."""

    def __init__(
        self,
        depth_intr: CameraIntrinsics,
        color_intr: CameraIntrinsics,
        T_color_depth: np.ndarray,
        range_m: tuple[float, float] = (0.07, 0.50),
        ref_depth_m: float | None = None,
        max_parallax_px: float | None = None,
    ) -> None:
        u, v = np.meshgrid(np.arange(depth_intr.width), np.arange(depth_intr.height))
        rays = np.stack(
            ((u - depth_intr.cx) / depth_intr.fx, (v - depth_intr.cy) / depth_intr.fy, np.ones_like(u)),
            axis=-1,
        )
        rays = rays @ T_color_depth[:3, :3].T
        trans = T_color_depth[:3, 3]

        def lookup(z: float) -> np.ndarray:
            return _project_rs_color(rays * z + trans, color_intr)

        eff_ref = float(ref_depth_m) if ref_depth_m is not None else float(np.clip(np.sqrt(range_m[0] * range_m[1]), 0.16, 0.30))
        eff_max_px = (
            float(max_parallax_px)
            if max_parallax_px is not None
            else 0.30 * max(1.0, float(depth_intr.width) / 640.0)
        )
        mapping = lookup(eff_ref)
        self.max_parallax_error_px = max(
            float(np.linalg.norm(lookup(z) - mapping, axis=-1).max())
            for z in np.geomspace(max(range_m[0], 0.09), range_m[1], 7)
        )
        self.valid_for_fixed_plane = self.max_parallax_error_px <= eff_max_px
        self._map, self._frac = cv2.convertMaps(
            mapping[..., 0].astype(np.float32), mapping[..., 1].astype(np.float32), cv2.CV_16SC2
        )

    def remap(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self._map, self._frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _query_max_common_rgbd_resolution_by_serial(serial: str) -> tuple[int, int, list[int]] | None:
    """Query highest common RGB8+Z16 resolution in an isolated scope so V4L2 fds close before pipeline.start()."""
    import gc
    import pyrealsense2 as rs

    color_wh: dict[tuple[int, int], set[int]] = {}
    depth_wh: dict[tuple[int, int], set[int]] = {}
    ctx = rs.context()
    for dev in ctx.query_devices():
        if dev.get_info(rs.camera_info.serial_number) != serial:
            continue
        for sensor in dev.query_sensors():
            for prof in sensor.get_stream_profiles():
                if not prof.is_video_stream_profile():
                    continue
                vp = prof.as_video_stream_profile()
                wh = (int(vp.width()), int(vp.height()))
                if vp.stream_type() == rs.stream.color and vp.format() == rs.format.rgb8:
                    color_wh.setdefault(wh, set()).add(int(vp.fps()))
                elif vp.stream_type() == rs.stream.depth and vp.format() == rs.format.z16:
                    depth_wh.setdefault(wh, set()).add(int(vp.fps()))
        break
    del ctx
    gc.collect()
    common = set(color_wh.keys()) & set(depth_wh.keys())
    if not common:
        return None
    best_wh = max(common, key=lambda wh: (wh[0] * wh[1], wh[0]))
    common_fps = sorted(color_wh[best_wh] & depth_wh[best_wh], reverse=True)
    return best_wh[0], best_wh[1], (common_fps or [30, 15])


class RealSenseCamera(CameraSource):
    """Intel RealSense RGB-D camera source (D405 / D435i) returning aligned RGB + metric Depth."""

    def __init__(
        self,
        *,
        model_filter: str = "D405",
        serial: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        max_resolution: bool = True,
        range_m: tuple[float, float] = (0.07, 0.50),
        crop_xywh: tuple[int, int, int, int] | None = None,
        optical_frame: str | None = None,
        exposure_us: float | None = None,
        gain: float | None = None,
        white_balance: float | None = None,
        power_line_frequency: int = 1,
        auto_lock_isp: bool = True,
    ) -> None:
        self.model_filter = str(model_filter)
        self.serial = serial
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.max_resolution = bool(max_resolution)
        self.range_m = (float(range_m[0]), float(range_m[1]))
        self.crop_xywh = tuple(int(v) for v in crop_xywh) if crop_xywh is not None else None
        self.optical_frame = optical_frame or f"{model_filter.lower()}_depth_optical_frame"
        self.exposure_us = exposure_us
        self.gain = gain
        self.white_balance = white_balance
        self.power_line_frequency = int(power_line_frequency)  # 1 = 50Hz, 2 = 60Hz, 3 = Auto
        self.auto_lock_isp = bool(auto_lock_isp)

        self._pipeline: Any = None
        self._device: Any = None
        self._intrinsics: CameraIntrinsics | None = None
        self._rectifier: _FastFixedPlaneRectifier | None = None
        self._rs_align: Any = None
        self._depth_scale: float = 1e-4
        self._threshold: Any = None
        self._to_disp: Any = None
        self._spatial: Any = None
        self._to_depth: Any = None
        self.info: dict[str, Any] = {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> RealSenseCamera:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            model_filter=cfg.get("model", "D405"),
            serial=cfg.get("serial"),
            width=int(cfg.get("width", 1280)),
            height=int(cfg.get("height", 720)),
            fps=int(cfg.get("fps", 30)),
            max_resolution=bool(cfg.get("max_resolution", "width" not in cfg)),
            range_m=tuple(cfg.get("range_m", (0.07, 0.50))),
            crop_xywh=tuple(cfg["crop_xywh"]) if cfg.get("crop_xywh") else None,
            optical_frame=cfg.get("optical_frame"),
            exposure_us=cfg.get("exposure_us"),
            gain=cfg.get("gain"),
            white_balance=cfg.get("white_balance"),
            power_line_frequency=int(cfg.get("power_line_frequency", 1)),
            auto_lock_isp=bool(cfg.get("auto_lock_isp", True)),
        )

    @property
    def intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is None:
            raise RuntimeError("RealSenseCamera is not open yet.")
        return self._intrinsics

    def open(self) -> dict[str, Any]:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 is required for RealSenseCamera.") from exc

        serial = self.serial
        matched_name = ""
        if serial is None:
            for dev in rs.context().query_devices():
                name = dev.get_info(rs.camera_info.name)
                if self.model_filter.lower() in name.lower():
                    serial = dev.get_info(rs.camera_info.serial_number)
                    matched_name = name
                    break
            if serial is None:
                avail = [d.get_info(rs.camera_info.name) for d in rs.context().query_devices()]
                raise RuntimeError(f"No RealSense matching {self.model_filter!r} found. Available: {avail}")

        fps_candidates = [self.fps, 30, 15] if self.width > 848 else [self.fps, 30, 60, 15]
        if self.max_resolution and "d405" not in self.model_filter.lower():
            max_res = _query_max_common_rgbd_resolution_by_serial(serial)
            if max_res is not None:
                self.width, self.height, sup_fps = max_res
                fps_candidates = ([self.fps] if self.fps in sup_fps else []) + sup_fps
        elif self.max_resolution and "d405" in self.model_filter.lower():
            self.width, self.height = 1280, 720
            fps_candidates = [self.fps, 30, 15]

        errors: list[str] = []
        profile = None
        for fps_try in dict.fromkeys(fps_candidates):
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, fps_try)
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, fps_try)
            try:
                profile = pipeline.start(config)
                self._pipeline = pipeline
                self.fps = fps_try
                break
            except RuntimeError as exc:
                errors.append(f"{self.width}x{self.height}@{fps_try}Hz: {exc}")
        if profile is None or self._pipeline is None:
            raise RuntimeError("Failed to start RealSense stream: " + "; ".join(errors))

        try:
            device = profile.get_device()
            self._device = device
            matched_name = device.get_info(rs.camera_info.name)
            self._depth_scale = float(device.first_depth_sensor().get_depth_scale())

            isp_info = self._configure_isp(device)

            dp = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            cp = profile.get_stream(rs.stream.color).as_video_stream_profile()
            di, ci = dp.intrinsics, cp.intrinsics
            depth_intr = CameraIntrinsics(
                width=di.width, height=di.height, fx=di.fx, fy=di.fy, cx=di.ppx, cy=di.ppy,
                dist_coeffs=tuple(di.coeffs), distortion_model=str(di.model), crop_xywh=self.crop_xywh,
            )
            color_intr = CameraIntrinsics(
                width=ci.width, height=ci.height, fx=ci.fx, fy=ci.fy, cx=ci.ppx, cy=ci.ppy,
                dist_coeffs=tuple(ci.coeffs), distortion_model=str(ci.model),
            )
            ext = dp.get_extrinsics_to(cp)
            T_cd = np.eye(4, dtype=np.float64)
            T_cd[:3, :3] = np.reshape(ext.rotation, (3, 3), order="F")
            T_cd[:3, 3] = ext.translation

            rect = _FastFixedPlaneRectifier(depth_intr, color_intr, T_cd, self.range_m)
            if rect.valid_for_fixed_plane:
                self._rectifier = rect
                self._rs_align = None
                self._intrinsics = depth_intr
                align_mode = f"fast_fixed_plane_to_depth (parallax={rect.max_parallax_error_px:.4f}px)"
            else:
                # For D435i etc. where baseline between RGB and depth is larger, align depth to color grid
                self._rectifier = None
                self._rs_align = rs.align(rs.stream.color)
                self._intrinsics = color_intr
                align_mode = "rs_align_depth_to_color"

            self._threshold = rs.threshold_filter(*self.range_m)
            self._to_disp = rs.disparity_transform(True)
            self._spatial = rs.spatial_filter()
            self._spatial.set_option(rs.option.filter_magnitude, 1)
            self._spatial.set_option(rs.option.filter_smooth_alpha, 0.55)
            self._spatial.set_option(rs.option.filter_smooth_delta, 8)
            self._spatial.set_option(rs.option.holes_fill, 0)
            self._to_depth = rs.disparity_transform(False)

            # Warm up stream with final locked ISP
            for _ in range(3):
                self._pipeline.wait_for_frames(3000)

            self.info = {
                "type": "realsense",
                "name": matched_name,
                "serial": serial,
                "firmware": device.get_info(rs.camera_info.firmware_version),
                "fps": self.fps,
                "depth_scale_m": self._depth_scale,
                "alignment": align_mode,
                "optical_frame": self.optical_frame,
                "intrinsics": self._intrinsics.to_dict(),
                "isp": isp_info,
            }
            return dict(self.info)
        except BaseException:
            self.close()
            raise

    def _configure_isp(self, device: Any) -> dict[str, Any]:
        """Configure anti-flicker, foreground-aware non-clipping exposure, low-noise gain, and neutral locked WB."""
        import pyrealsense2 as rs

        assert self._pipeline is not None
        exp_sensor = next((s for s in device.query_sensors() if s.supports(rs.option.exposure)), None)
        wb_sensor = next((s for s in device.query_sensors() if s.supports(rs.option.white_balance)), None)

        for s in device.query_sensors():
            if self.power_line_frequency is not None and s.supports(rs.option.power_line_frequency):
                try:
                    s.set_option(rs.option.power_line_frequency, float(self.power_line_frequency))
                except Exception:
                    pass

        def _grab_rgbd(flush: int = 4) -> tuple[np.ndarray, np.ndarray]:
            fs = None
            for _ in range(max(1, flush)):
                fs = self._pipeline.wait_for_frames(2500)
            assert fs is not None
            rgb_a = np.asanyarray(fs.get_color_frame().get_data())
            dep_a = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * self._depth_scale
            return rgb_a, dep_a

        # 1. Exposure & Gain: explicit manual override OR foreground-aware anti-clipping metering at base gain=16
        fg_mask: np.ndarray | None = None
        if exp_sensor is not None:
            exp_rng = exp_sensor.get_option_range(rs.option.exposure)
            gain_rng = exp_sensor.get_option_range(rs.option.gain) if exp_sensor.supports(rs.option.gain) else None
            if self.exposure_us is not None or self.gain is not None or not self.auto_lock_isp:
                if self.exposure_us is not None or self.gain is not None:
                    self.set_exposure_gain(self.exposure_us, self.gain)
                rgb_cur, dep_cur = _grab_rgbd(flush=4)
                fg_mask = (dep_cur > max(self.range_m[0], 0.08)) & (dep_cur < min(self.range_m[1], 0.44))
            else:
                if exp_sensor.supports(rs.option.enable_auto_exposure):
                    exp_sensor.set_option(rs.option.enable_auto_exposure, 0.0)
                base_gain = float(gain_rng.min) if gain_rng is not None else 16.0
                cur_gain = base_gain
                cur_exp = float(np.clip(10000.0, exp_rng.min, exp_rng.max))  # 10ms = exact 50Hz half-period
                if gain_rng is not None:
                    exp_sensor.set_option(rs.option.gain, cur_gain)
                exp_sensor.set_option(rs.option.exposure, cur_exp)

                for _ in range(2):
                    rgb_cur, dep_cur = _grab_rgbd(flush=4)
                    cand_fg = (dep_cur > max(self.range_m[0], 0.08)) & (dep_cur < min(self.range_m[1], 0.44))
                    fg_mask = cand_fg if int(cand_fg.sum()) > 1500 else np.ones(dep_cur.shape, dtype=bool)
                    gray_fg = cv2.cvtColor(rgb_cur, cv2.COLOR_RGB2GRAY)[fg_mask]
                    p95 = float(np.percentile(gray_fg, 95))
                    sat_pct = float((gray_fg > 245).mean() * 100.0)
                    if sat_pct > 1.8 or p95 > 218.0:
                        scale = min(0.85, 192.0 / max(p95, 1.0))
                        cur_exp = float(np.clip(round(cur_exp * scale / 200.0) * 200.0, max(exp_rng.min, 2000.0), exp_rng.max))
                        exp_sensor.set_option(rs.option.exposure, cur_exp)
                    elif p95 < 135.0:
                        scale = min(2.0, 185.0 / max(p95, 20.0))
                        new_exp = min(cur_exp * scale, 20000.0, float(exp_rng.max))
                        if abs(new_exp - 10000.0) < 1200.0:
                            new_exp = 10000.0
                        elif abs(new_exp - 20000.0) < 2000.0:
                            new_exp = 20000.0
                        else:
                            new_exp = round(new_exp / 500.0) * 500.0
                        if new_exp >= 19500.0 and p95 * (new_exp / max(cur_exp, 1.0)) < 140.0 and gain_rng is not None:
                            cur_gain = float(np.clip(round(base_gain * 1.5), gain_rng.min, min(gain_rng.max, 48.0)))
                            exp_sensor.set_option(rs.option.gain, cur_gain)
                        cur_exp = float(np.clip(new_exp, exp_rng.min, exp_rng.max))
                        exp_sensor.set_option(rs.option.exposure, cur_exp)
                    else:
                        break
                self.exposure_us = cur_exp
                self.gain = cur_gain

        # 2. White Balance: explicit manual override OR fast bisection for neutral R==B on unsaturated foreground, then hard-lock
        if wb_sensor is not None:
            wb_rng = wb_sensor.get_option_range(rs.option.white_balance)
            if self.white_balance is not None:
                if wb_sensor.supports(rs.option.enable_auto_white_balance):
                    wb_sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
                wb_val = float(np.clip(round(float(self.white_balance) / wb_rng.step) * wb_rng.step, wb_rng.min, wb_rng.max))
                wb_sensor.set_option(rs.option.white_balance, wb_val)
                self.white_balance = wb_val
            elif self.auto_lock_isp:
                if wb_sensor.supports(rs.option.enable_auto_white_balance):
                    wb_sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
                lo_k, hi_k = float(wb_rng.min), min(float(wb_rng.max), 5800.0)
                best_k = 3650.0
                best_abs = 1e9
                probe_k = 3650.0
                for _ in range(4):
                    probe_k = float(np.clip(round(probe_k / wb_rng.step) * wb_rng.step, wb_rng.min, wb_rng.max))
                    wb_sensor.set_option(rs.option.white_balance, probe_k)
                    rgb_w, dep_w = _grab_rgbd(flush=4)
                    if fg_mask is None or int(fg_mask.sum()) < 1500:
                        cand = (dep_w > max(self.range_m[0], 0.08)) & (dep_w < min(self.range_m[1], 0.44))
                        fg_mask = cand if int(cand.sum()) > 1500 else np.ones(dep_w.shape, dtype=bool)
                    gray_w = cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY)
                    neu = fg_mask & (gray_w > 55) & (gray_w < 220)
                    if int(neu.sum()) < 300:
                        neu = (gray_w > 55) & (gray_w < 220)
                    if int(neu.sum()) < 100:
                        best_k = probe_k
                        break
                    rb_diff = float(rgb_w[neu, 0].mean()) - float(rgb_w[neu, 2].mean())
                    if abs(rb_diff) < best_abs:
                        best_abs = abs(rb_diff)
                        best_k = probe_k
                    if abs(rb_diff) <= 3.5:
                        break
                    # Higher WB Kelvin increases R relative to B
                    if rb_diff > 0.0:
                        hi_k = probe_k
                        probe_k = 0.5 * (lo_k + probe_k)
                    else:
                        lo_k = probe_k
                        probe_k = 0.5 * (probe_k + hi_k)
                best_k = float(np.clip(round(best_k / wb_rng.step) * wb_rng.step, wb_rng.min, wb_rng.max))
                wb_sensor.set_option(rs.option.white_balance, best_k)
                self.white_balance = best_k

        rgb_fin, dep_fin = _grab_rgbd(flush=3)
        cand_fin = (dep_fin > max(self.range_m[0], 0.08)) & (dep_fin < min(self.range_m[1], 0.44))
        fg_fin = cand_fin if int(cand_fin.sum()) > 1500 else np.ones(dep_fin.shape, dtype=bool)
        gray_fin = cv2.cvtColor(rgb_fin, cv2.COLOR_RGB2GRAY)[fg_fin]
        rgb_mean = rgb_fin[fg_fin].mean(axis=0)
        return {
            "exposure_us": float(exp_sensor.get_option(rs.option.exposure)) if exp_sensor is not None else self.exposure_us,
            "gain": float(exp_sensor.get_option(rs.option.gain)) if (exp_sensor is not None and exp_sensor.supports(rs.option.gain)) else self.gain,
            "white_balance": float(wb_sensor.get_option(rs.option.white_balance)) if wb_sensor is not None else self.white_balance,
            "auto_exposure_locked": bool(exp_sensor is not None and exp_sensor.supports(rs.option.enable_auto_exposure) and exp_sensor.get_option(rs.option.enable_auto_exposure) == 0),
            "auto_wb_locked": bool(wb_sensor is not None and wb_sensor.supports(rs.option.enable_auto_white_balance) and wb_sensor.get_option(rs.option.enable_auto_white_balance) == 0),
            "power_line_frequency": self.power_line_frequency,
            "fg_lum_p50": round(float(np.percentile(gray_fin, 50)), 1),
            "fg_lum_p95": round(float(np.percentile(gray_fin, 95)), 1),
            "fg_sat_pct": round(float((gray_fin > 245).mean() * 100.0), 2),
            "fg_rgb_mean": [round(float(c), 1) for c in rgb_mean],
        }

    def set_exposure_gain(self, exposure_us: float | None = None, gain: float | None = None) -> None:
        if self._device is None:
            return
        import pyrealsense2 as rs

        for val, opt in ((exposure_us, rs.option.exposure), (gain, rs.option.gain)):
            if val is None:
                continue
            for sensor in self._device.query_sensors():
                if sensor.supports(opt):
                    if sensor.supports(rs.option.enable_auto_exposure):
                        sensor.set_option(rs.option.enable_auto_exposure, 0)
                    sensor.set_option(opt, float(val))
                    break

    def read_frame(self, timeout_ms: int = 2000) -> FrameBundle | None:
        if self._pipeline is None or self._intrinsics is None:
            raise RuntimeError("RealSenseCamera is not open.")
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms)
        except RuntimeError:
            return None
        ts = time.monotonic()
        if self._rs_align is not None:
            frames = self._rs_align.process(frames)
        c_fr = frames.get_color_frame()
        d_fr = frames.get_depth_frame()
        if not c_fr or not d_fr:
            return None

        rgb_raw = np.asanyarray(c_fr.get_data())
        rgb = self._rectifier.remap(rgb_raw) if self._rectifier is not None else rgb_raw.copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        filtered = self._to_depth.process(
            self._spatial.process(self._to_disp.process(self._threshold.process(d_fr)))
        )
        depth_m = np.asanyarray(filtered.get_data()).astype(np.float32) * self._depth_scale
        lo, hi = self.range_m
        depth_m[(depth_m < lo) | (depth_m > hi)] = 0.0

        return FrameBundle(
            gray=gray,
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=self._intrinsics,
            optical_frame=self.optical_frame,
            timestamp_s=ts,
            meta={"serial": self.info.get("serial"), "model": self.info.get("name")},
        )

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
                self._device = None
