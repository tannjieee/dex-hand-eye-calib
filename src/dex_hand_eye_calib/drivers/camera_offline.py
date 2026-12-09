"""Offline image folder camera source for hardware-free replay and testing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle
from dex_hand_eye_calib.drivers.camera_base import CameraSource


class ImageFolderCamera(CameraSource):
    """Sequential camera reader backed by a directory of PNG/JPG images."""

    def __init__(
        self,
        folder: str | Path,
        intrinsics: CameraIntrinsics,
        *,
        pattern: str = "*.png",
        optical_frame: str = "camera_optical_frame",
    ) -> None:
        self.folder = Path(folder)
        self._intrinsics = intrinsics
        self.pattern = pattern
        self.optical_frame = optical_frame
        self._paths: list[Path] = []
        self._idx = 0

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    def open(self) -> dict[str, Any]:
        self._paths = sorted(self.folder.glob(self.pattern))
        self._idx = 0
        if not self._paths:
            raise FileNotFoundError(f"No images matching {self.pattern!r} in {self.folder}")
        return {"type": "image_folder", "folder": str(self.folder), "count": len(self._paths)}

    def read_frame(self, timeout_ms: int = 1000) -> FrameBundle | None:
        if not self._paths:
            return None
        path = self._paths[self._idx % len(self._paths)]
        self._idx += 1
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            gray = img
            rgb = None
        else:
            rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return FrameBundle(
            gray=gray,
            rgb=rgb,
            depth_m=None,
            intrinsics=self._intrinsics,
            optical_frame=self.optical_frame,
            timestamp_s=float(self._idx),
            meta={"source_file": path.name},
        )

    def close(self) -> None:
        self._paths = []
