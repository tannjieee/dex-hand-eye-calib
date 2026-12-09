"""Sub-pixel planar chessboard camera intrinsic calibration with outlier pruning & YAML/JSON export."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.types import CameraIntrinsics


@dataclass
class ChessboardSample:
    """Accepted chessboard frame with sub-pixel corner coordinates and quality diagnostics."""

    name: str
    corners_px: np.ndarray  # (N, 1, 2) float32
    sharpness: float
    area_ratio: float


@dataclass
class IntrinsicCalibrationReport:
    """Computed pinhole intrinsics, distortion coefficients, and per-frame reprojection RMSE."""

    intrinsics: CameraIntrinsics
    rms_px: float
    mean_error_px: float
    median_error_px: float
    max_error_px: float
    num_images_used: int
    num_images_pruned: int
    per_image_rmse_px: list[tuple[str, float]]
    board_cols: int
    board_rows: int
    square_size_mm: float

    def to_camera_yaml_dict(
        self,
        *,
        camera_type: str = "hikrobot_mvs",
        optical_frame: str = "camera_optical_frame",
        roi_offset_xy: tuple[int, int] = (0, 0),
        full_sensor_wh: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        intr = self.intrinsics
        ox, oy = int(roi_offset_xy[0]), int(roi_offset_xy[1])
        fw, fh = full_sensor_wh if full_sensor_wh is not None else (intr.width + ox, intr.height + oy)
        k1, k2, p1, p2, k3 = intr.dist_array().tolist()
        return {
            "type": camera_type,
            "optical_frame": optical_frame,
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
            "reprojection_rms_px": round(float(self.rms_px), 4),
            "sensor": {"full_width": int(fw), "full_height": int(fh)},
            "roi": {"offset_x": ox, "offset_y": oy, "width": int(intr.width), "height": int(intr.height)},
            "intrinsics": {
                "fx": round(float(intr.fx), 6),
                "fy": round(float(intr.fy), 6),
                "cx": round(float(intr.cx) + ox, 6),
                "cy": round(float(intr.cy) + oy, 6),
            },
            "distortion": {
                "k1": round(k1, 8),
                "k2": round(k2, 8),
                "p1": round(p1, 8),
                "p2": round(p2, 8),
                "k3": round(k3, 8),
            },
        }


def make_chessboard_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """Generate planar chessboard 3D inner-corner coordinates in meters (Z = 0)."""
    sq_m = float(square_mm) * 1e-3
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq_m
    return objp


def detect_chessboard_subpixel(
    gray: np.ndarray,
    cols: int,
    rows: int,
) -> tuple[bool, np.ndarray | None]:
    """Detect chessboard inner corners using sector-based sub-pixel detector with classic fallback."""
    pattern = (int(cols), int(rows))
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags_sb)
    if ok and corners is not None:
        return True, corners.astype(np.float32)

    flags_classic = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags_classic)
    if not ok or corners is None:
        return False, None
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    refined = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), term)
    return True, refined.astype(np.float32)


def calibrate_intrinsics_from_samples(
    samples: list[ChessboardSample],
    image_size_wh: tuple[int, int],
    *,
    cols: int = 11,
    rows: int = 8,
    square_mm: float = 15.0,
    outlier_rmse_thresh_px: float = 0.85,
    min_samples: int = 6,
) -> IntrinsicCalibrationReport:
    """Solve Brown-Conrady 5-parameter camera intrinsics with automatic high-RMSE outlier frame pruning."""
    if len(samples) < min_samples:
        raise ValueError(f"Need at least {min_samples} valid chessboard views, got {len(samples)}.")
    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    objp = make_chessboard_object_points(cols, rows, square_mm)

    active = list(samples)
    pruned = 0
    while True:
        obj_list = [objp for _ in active]
        img_list = [s.corners_px for s in active]
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_list, img_list, (w, h), None, None)

        per_err: list[tuple[str, float]] = []
        for s, rv, tv in zip(active, rvecs, tvecs):
            proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
            diff = proj.reshape(-1, 2) - s.corners_px.reshape(-1, 2)
            rmse_i = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
            per_err.append((s.name, rmse_i))

        worst_idx = int(np.argmax([e for _, e in per_err]))
        worst_err = per_err[worst_idx][1]
        if (
            len(active) > min_samples
            and worst_err > float(outlier_rmse_thresh_px)
            and worst_err > 1.8 * float(np.median([e for _, e in per_err]))
        ):
            active.pop(worst_idx)
            pruned += 1
            continue
        break

    errs = np.array([e for _, e in per_err], dtype=np.float64)
    d5 = dist.reshape(-1)
    coeffs = tuple(float(d5[i]) if i < d5.size else 0.0 for i in range(5))
    intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        dist_coeffs=coeffs,
        distortion_model="plumb_bob",
    )
    return IntrinsicCalibrationReport(
        intrinsics=intr,
        rms_px=float(rms),
        mean_error_px=float(errs.mean()),
        median_error_px=float(np.median(errs)),
        max_error_px=float(errs.max()),
        num_images_used=len(active),
        num_images_pruned=pruned,
        per_image_rmse_px=[(n, round(e, 4)) for n, e in per_err],
        board_cols=int(cols),
        board_rows=int(rows),
        square_size_mm=float(square_mm),
    )


def calibrate_intrinsics_from_directory(
    images_dir: str | Path,
    *,
    cols: int = 11,
    rows: int = 8,
    square_mm: float = 15.0,
    outlier_rmse_thresh_px: float = 0.85,
    out_yaml: str | Path | None = None,
) -> IntrinsicCalibrationReport:
    """Detect chessboard corners across all images in `images_dir` and solve camera intrinsics."""
    root = Path(images_dir).expanduser().resolve()
    paths = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif")
    )
    if not paths:
        raise FileNotFoundError(f"No image files found in {root}")

    samples: list[ChessboardSample] = []
    img_wh: tuple[int, int] | None = None
    for p in paths:
        raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        h, w = raw.shape[:2]
        if img_wh is None:
            img_wh = (w, h)
        elif img_wh != (w, h):
            continue
        ok, corners = detect_chessboard_subpixel(raw, cols, rows)
        if not ok or corners is None:
            continue
        sharp = float(cv2.Laplacian(raw, cv2.CV_64F).var())
        hull = cv2.convexHull(corners.reshape(-1, 2))
        area_ratio = float(cv2.contourArea(hull)) / float(max(w * h, 1))
        samples.append(ChessboardSample(name=p.name, corners_px=corners, sharpness=sharp, area_ratio=area_ratio))

    assert img_wh is not None
    report = calibrate_intrinsics_from_samples(
        samples,
        img_wh,
        cols=cols,
        rows=rows,
        square_mm=square_mm,
        outlier_rmse_thresh_px=outlier_rmse_thresh_px,
    )
    if out_yaml is not None:
        out_p = Path(out_yaml).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(yaml.safe_dump(report.to_camera_yaml_dict(), sort_keys=False), encoding="utf-8")
    return report
