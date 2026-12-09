"""Abstract CameraSource interface supporting RGB, Mono, RGB-D, and offline cameras."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle


class CameraSource(ABC):
    """Unified camera interface for calibration capture and live preview."""

    @abstractmethod
    def open(self) -> dict[str, Any]:
        """Connect/start stream and return camera metadata dict."""

    @abstractmethod
    def close(self) -> None:
        """Stop stream and release hardware resources."""

    @abstractmethod
    def read_frame(self, timeout_ms: int = 2000) -> FrameBundle | None:
        """Grab one FrameBundle (gray, optional rgb, optional metric depth_m, intrinsics)."""

    @property
    @abstractmethod
    def intrinsics(self) -> CameraIntrinsics:
        """Return active stream intrinsics."""

    def set_exposure_gain(self, exposure_us: float | None = None, gain: float | None = None) -> None:
        """Optional runtime exposure/gain override (no-op if unsupported)."""

    def capture_averaged(
        self,
        num_frames: int = 8,
        *,
        flush_frames: int = 2,
        timeout_ms: int = 2000,
    ) -> FrameBundle:
        """Capture and temporally average `num_frames` frames for sub-pixel clean edges."""
        for _ in range(max(0, int(flush_frames))):
            self.read_frame(timeout_ms=timeout_ms)

        grays: list[np.ndarray] = []
        rgbs: list[np.ndarray] = []
        depths: list[np.ndarray] = []
        last: FrameBundle | None = None

        for _ in range(max(1, int(num_frames))):
            fr = self.read_frame(timeout_ms=timeout_ms)
            if fr is None:
                continue
            last = fr
            grays.append(fr.gray.astype(np.float32))
            if fr.rgb is not None:
                rgbs.append(fr.rgb.astype(np.float32))
            if fr.depth_m is not None:
                depths.append(fr.depth_m.astype(np.float32))

        if last is None or not grays:
            raise RuntimeError("CameraSource failed to capture any frames during capture_averaged.")

        gray_avg = np.clip(np.round(np.mean(grays, axis=0)), 0, 255).astype(np.uint8)
        rgb_avg = (
            np.clip(np.round(np.mean(rgbs, axis=0)), 0, 255).astype(np.uint8)
            if len(rgbs) == len(grays)
            else None
        )
        depth_avg: np.ndarray | None = None
        if len(depths) == len(grays):
            stack = np.stack(depths, axis=0)
            valid = np.isfinite(stack) & (stack > 0.0)
            cnt = np.sum(valid, axis=0)
            sum_d = np.sum(np.where(valid, stack, 0.0), axis=0)
            depth_avg = np.where(cnt >= max(1, len(depths) // 2), sum_d / np.maximum(cnt, 1), 0.0).astype(np.float32)

        return FrameBundle(
            gray=gray_avg,
            rgb=rgb_avg,
            depth_m=depth_avg,
            intrinsics=last.intrinsics,
            optical_frame=last.optical_frame,
            timestamp_s=last.timestamp_s,
            meta={**last.meta, "averaged_frames": len(grays)},
        )

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
