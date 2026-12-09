"""Unit tests for calibrated MuJoCo MJCF zero-offset baking and chessboard intrinsic calibration."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from dex_hand_eye_calib.core.intrinsics import (
    ChessboardSample,
    calibrate_intrinsics_from_samples,
    detect_chessboard_subpixel,
    make_chessboard_object_points,
)
from dex_hand_eye_calib.io.mjcf_exporter import (
    bake_joint_zeros_into_mjcf,
    verify_baked_mjcf_equivalence,
)
from dex_hand_eye_calib.models.hand_spec import load_hand_spec


def test_bake_joint_zeros_into_revo3_mjcf_exact_kinematics_and_tendons(tmp_path: Path) -> None:
    spec = load_hand_spec("revo3_right")
    rng = np.random.default_rng(1234)
    dq_deg = rng.uniform(-3.0, 3.0, size=spec.dof)
    dq_rad = np.deg2rad(dq_deg)

    out_xml = tmp_path / "revo3_right_calibrated.xml"
    summary = bake_joint_zeros_into_mjcf(
        spec.model_path,
        spec.canonical_joint_names,
        dq_rad,
        out_xml,
        standalone=False,
        verify_equivalence=True,
    )
    assert out_xml.is_file()
    assert summary["joints_updated"] == 21
    assert summary["tendons_updated"] == 2  # thumb_diff_0 and thumb_diff_1
    assert summary["actuators_updated"] == 21
    assert summary["equivalence_check"]["passed"] is True
    assert summary["equivalence_check"]["max_xpos_err_m"] < 1e-5


def test_bake_joint_zeros_standalone_toy_hand(tmp_path: Path) -> None:
    spec = load_hand_spec("toy_3finger_6dof")
    dq_rad = np.deg2rad(np.array([2.5, -1.5, 3.0, -2.0, 1.2, -2.8]))
    out_xml = tmp_path / "standalone_export" / "toy_calibrated.xml"
    summary = bake_joint_zeros_into_mjcf(
        spec.model_path,
        spec.canonical_joint_names,
        dq_rad,
        out_xml,
        standalone=True,
        verify_equivalence=True,
    )
    assert out_xml.is_file()
    assert summary["equivalence_check"]["passed"] is True
    eq = verify_baked_mjcf_equivalence(spec.model_path, out_xml, spec.canonical_joint_names, dq_rad)
    assert eq["passed"]


def test_chessboard_intrinsics_recovery_and_outlier_pruning() -> None:
    w, h = 640, 480
    cols, rows, sq_mm = 9, 6, 20.0
    K_gt = np.array([[525.0, 0.0, 318.0], [0.0, 524.0, 241.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.array([-0.08, 0.12, 0.0005, -0.0004, 0.0], dtype=np.float64)
    objp = make_chessboard_object_points(cols, rows, sq_mm)

    rng = np.random.default_rng(77)
    samples: list[ChessboardSample] = []
    poses = [
        (np.array([0.15, -0.10, 0.05]), np.array([-0.08, -0.05, 0.36])),
        (np.array([-0.22, 0.14, -0.08]), np.array([-0.10, -0.06, 0.40])),
        (np.array([0.28, 0.18, 0.12]), np.array([-0.06, -0.04, 0.38])),
        (np.array([-0.18, -0.24, 0.20]), np.array([-0.09, -0.03, 0.42])),
        (np.array([0.05, 0.30, -0.25]), np.array([-0.05, -0.07, 0.39])),
        (np.array([-0.30, 0.05, 0.15]), np.array([-0.11, -0.04, 0.41])),
        (np.array([0.20, -0.26, -0.18]), np.array([-0.07, -0.05, 0.37])),
        (np.array([-0.10, 0.22, 0.28]), np.array([-0.08, -0.08, 0.43])),
    ]
    for idx, (rvec, tvec) in enumerate(poses):
        proj, _ = cv2.projectPoints(objp, rvec.astype(np.float64), tvec.astype(np.float64), K_gt, dist_gt)
        noisy = proj.astype(np.float32) + rng.normal(0.0, 0.08, size=proj.shape).astype(np.float32)
        samples.append(ChessboardSample(name=f"view_{idx:02d}.png", corners_px=noisy, sharpness=250.0, area_ratio=0.35))

    # Inject 1 corrupted outlier view (+6 px corner glitch) to verify automatic outlier pruning
    bad_corners = samples[0].corners_px.copy()
    bad_corners[:10] += 6.5
    samples.append(ChessboardSample(name="corrupted_outlier.png", corners_px=bad_corners, sharpness=80.0, area_ratio=0.3))

    rep = calibrate_intrinsics_from_samples(
        samples, (w, h), cols=cols, rows=rows, square_mm=sq_mm, outlier_rmse_thresh_px=0.6, min_samples=6
    )
    assert rep.num_images_pruned == 1
    assert rep.num_images_used == 8
    assert rep.rms_px < 0.25
    assert abs(rep.intrinsics.fx - 525.0) < 2.5
    assert abs(rep.intrinsics.fy - 524.0) < 2.5
    assert abs(rep.intrinsics.cx - 318.0) < 2.5
    assert abs(rep.intrinsics.cy - 241.0) < 2.5

    # Also smoke-test synthetic rendered chessboard detection
    board_img = np.full((360, 480), 235, dtype=np.uint8)
    sq = 34
    ox, oy = 45, 35
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board_img[oy + r * sq : oy + (r + 1) * sq, ox + c * sq : ox + (c + 1) * sq] = 20
    ok, det = detect_chessboard_subpixel(board_img, 9, 6)
    assert ok and det is not None and det.shape == (54, 1, 2)
