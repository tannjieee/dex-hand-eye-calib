"""Hikrobot MVS industrial camera driver (GigE / USB3, Mono8 / BayerGB8)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle
from dex_hand_eye_calib.drivers.camera_base import CameraSource


class HikrobotMvsCamera(CameraSource):
    """Hikrobot MVS SDK camera wrapper with explicit exposure, gain, gamma, and ROI support."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        device_index: int = 0,
        exposure_us: float | None = None,
        gain: float | None = None,
        gamma: float | None = None,
        frame_rate: float | None = None,
    ) -> None:
        self.cfg = dict(config)
        self.device_index = int(device_index)
        cap = dict(self.cfg.get("capture", {}))
        if exposure_us is not None:
            cap["exposure_time"] = float(exposure_us)
        if gain is not None:
            cap["gain"] = float(gain)
        if gamma is not None:
            cap["gamma"] = float(gamma)
        if frame_rate is not None:
            cap["frame_rate"] = float(frame_rate)
        self.cfg["capture"] = cap

        roi = self.cfg.get("roi", {})
        sensor = self.cfg.get("sensor", {})
        intr = self.cfg["intrinsics"]
        dist = self.cfg.get("distortion", {})
        ox = int(roi.get("offset_x", 0))
        oy = int(roi.get("offset_y", 0))
        w = int(roi.get("width", sensor.get("full_width", 1440)))
        h = int(roi.get("height", sensor.get("full_height", 1080)))
        self._intrinsics = CameraIntrinsics(
            width=w,
            height=h,
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["cx"]) - ox,
            cy=float(intr["cy"]) - oy,
            dist_coeffs=(
                float(dist.get("k1", 0.0)),
                float(dist.get("k2", 0.0)),
                float(dist.get("p1", 0.0)),
                float(dist.get("p2", 0.0)),
                float(dist.get("k3", 0.0)),
            ),
            distortion_model="plumb_bob",
        )
        self.optical_frame = str(self.cfg.get("optical_frame", "hikrobot_optical_frame"))
        self.cam: Any = None
        self._mv_module: Any = None
        self._out: Any = None
        self._string_at: Any = None
        self._mono8_type: int = 0
        self.info: dict[str, Any] = {}

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        exposure_us: float | None = None,
        gain: float | None = None,
        gamma: float | None = None,
        frame_rate: float | None = None,
    ) -> HikrobotMvsCamera:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(cfg, exposure_us=exposure_us, gain=gain, gamma=gamma, frame_rate=frame_rate)

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    def open(self) -> dict[str, Any]:
        os.environ.setdefault("MVCAM_COMMON_RUNENV", "/opt/MVS/lib")
        mvs = os.environ.get("MVS_PYTHON_PATH", "/opt/MVS/Samples/64/Python")
        if not os.path.isdir(os.path.join(mvs, "MvImport")):
            raise RuntimeError(f"Hikrobot MvImport not found at {mvs}/MvImport.")
        if mvs not in sys.path:
            sys.path.insert(0, mvs)

        from ctypes import POINTER, cast, string_at
        from MvImport.CameraParams_header import MVCC_FLOATVALUE  # type: ignore
        from MvImport.MvCameraControl_class import (  # type: ignore
            MV_ACCESS_Exclusive,
            MV_CC_DEVICE_INFO,
            MV_CC_DEVICE_INFO_LIST,
            MV_FRAME_OUT,
            MV_GIGE_DEVICE,
            MV_GrabStrategy_LatestImagesOnly,
            MV_TRIGGER_MODE_OFF,
            MV_USB_DEVICE,
            MvCamera,
            PixelType_Gvsp_BayerGB8,
            PixelType_Gvsp_Mono8,
        )

        self._mv_module = MvCamera
        self._string_at = string_at
        self._mono8_type = PixelType_Gvsp_Mono8

        MvCamera.MV_CC_Initialize()
        devs = MV_CC_DEVICE_INFO_LIST()
        MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, devs)
        if devs.nDeviceNum == 0:
            MvCamera.MV_CC_Finalize()
            raise RuntimeError("No Hikrobot MVS camera found.")
        if self.device_index >= devs.nDeviceNum:
            MvCamera.MV_CC_Finalize()
            raise RuntimeError(f"Requested Hikrobot index {self.device_index}, found only {devs.nDeviceNum}.")

        cam = MvCamera()
        dev = cast(devs.pDeviceInfo[self.device_index], POINTER(MV_CC_DEVICE_INFO)).contents
        ret = cam.MV_CC_CreateHandle(dev)
        if ret != 0:
            MvCamera.MV_CC_Finalize()
            raise RuntimeError(f"MV_CC_CreateHandle failed: 0x{ret & 0xffffffff:x}")

        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            cam.MV_CC_DestroyHandle()
            MvCamera.MV_CC_Finalize()
            raise RuntimeError(f"MV_CC_OpenDevice failed: 0x{ret & 0xffffffff:x} (check if another process holds camera)")

        self.cam = cam
        try:
            cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
            cam.MV_CC_SetImageNodeNum(3)
            cam.MV_CC_SetGrabStrategy(MV_GrabStrategy_LatestImagesOnly)

            if cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_Mono8) == 0:
                px_mode = "Mono8"
            elif cam.MV_CC_SetEnumValue("PixelFormat", PixelType_Gvsp_BayerGB8) == 0:
                px_mode = "BayerGB8"
            else:
                px_mode = "auto"

            cap = self.cfg.get("capture", {})
            cam.MV_CC_SetEnumValue("ExposureAuto", 0)
            if "exposure_time" in cap:
                cam.MV_CC_SetFloatValue("ExposureTime", float(cap["exposure_time"]))
            cam.MV_CC_SetEnumValue("GainAuto", 0)
            if "gain" in cap:
                cam.MV_CC_SetFloatValue("Gain", float(cap["gain"]))
            if px_mode != "Mono8":
                # Lock white balance (Once=2 -> Off=0, or explicit off) so Bayer color never drifts
                cam.MV_CC_SetEnumValue("BalanceWhiteAuto", 0)
            gamma = cap.get("gamma")
            if gamma is not None and float(gamma) > 0:
                if cam.MV_CC_SetBoolValue("GammaEnable", True) == 0:
                    cam.MV_CC_SetFloatValue("Gamma", float(gamma))
            else:
                cam.MV_CC_SetBoolValue("GammaEnable", False)

            fps = float(cap.get("frame_rate", 30.0))
            if fps > 0:
                cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
                cam.MV_CC_SetFloatValue("AcquisitionFrameRate", fps)

            roi = self.cfg.get("roi", {})
            if roi:
                cam.MV_CC_SetIntValueEx("OffsetX", int(roi.get("offset_x", 0)))
                cam.MV_CC_SetIntValueEx("OffsetY", int(roi.get("offset_y", 0)))
                cam.MV_CC_SetIntValueEx("Width", int(roi.get("width", self._intrinsics.width)))
                cam.MV_CC_SetIntValueEx("Height", int(roi.get("height", self._intrinsics.height)))

            val = MVCC_FLOATVALUE()
            actual_exp = float(val.fCurValue) if cam.MV_CC_GetFloatValue("ExposureTime", val) == 0 else float(cap.get("exposure_time", 0.0))
            actual_gain = float(val.fCurValue) if cam.MV_CC_GetFloatValue("Gain", val) == 0 else float(cap.get("gain", 0.0))
            actual_fps = float(val.fCurValue) if cam.MV_CC_GetFloatValue("ResultingFrameRate", val) == 0 else fps

            ret = cam.MV_CC_StartGrabbing()
            if ret != 0:
                raise RuntimeError(f"MV_CC_StartGrabbing failed: 0x{ret & 0xffffffff:x}")
            self._out = MV_FRAME_OUT()

            # Flush initial buffer
            for _ in range(3):
                self.read_frame(timeout_ms=300)

            self.info = {
                "type": "hikrobot_mvs",
                "pixel_mode": px_mode,
                "exposure_time_us": actual_exp,
                "gain": actual_gain,
                "gamma": gamma,
                "fps": actual_fps,
                "optical_frame": self.optical_frame,
                "intrinsics": self._intrinsics.to_dict(),
            }
            return dict(self.info)
        except BaseException:
            self.close()
            raise

    def set_exposure_gain(self, exposure_us: float | None = None, gain: float | None = None) -> None:
        if self.cam is None:
            return
        if exposure_us is not None:
            self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
        if gain is not None:
            self.cam.MV_CC_SetFloatValue("Gain", float(gain))

    def read_frame(self, timeout_ms: int = 500) -> FrameBundle | None:
        if self.cam is None or self._out is None:
            raise RuntimeError("HikrobotMvsCamera is not open.")
        ret = self.cam.MV_CC_GetImageBuffer(self._out, int(timeout_ms))
        if ret != 0:
            return None
        ts = time.monotonic()
        n_h = self._out.stFrameInfo.nHeight
        n_w = self._out.stFrameInfo.nWidth
        px_type = self._out.stFrameInfo.enPixelType
        data = self._string_at(self._out.pBufAddr, self._out.stFrameInfo.nFrameLen)
        self.cam.MV_CC_FreeImageBuffer(self._out)

        if px_type == self._mono8_type:
            gray = np.frombuffer(data, dtype=np.uint8).reshape(n_h, n_w).copy()
            rgb = None
        else:
            bayer = np.frombuffer(data, dtype=np.uint8).reshape(n_h, n_w)
            bgr = cv2.cvtColor(bayer, cv2.COLOR_BayerGB2BGR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        return FrameBundle(
            gray=gray,
            rgb=rgb,
            depth_m=None,
            intrinsics=self._intrinsics,
            optical_frame=self.optical_frame,
            timestamp_s=ts,
            meta={"pixel_mode": self.info.get("pixel_mode")},
        )

    def close(self) -> None:
        if self.cam is not None:
            for fn in (self.cam.MV_CC_StopGrabbing, self.cam.MV_CC_CloseDevice, self.cam.MV_CC_DestroyHandle):
                try:
                    fn()
                except Exception:
                    pass
            self.cam = None
        if self._mv_module is not None:
            try:
                self._mv_module.MV_CC_Finalize()
            except Exception:
                pass
            self._mv_module = None
