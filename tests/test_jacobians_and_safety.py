"""Unit tests for analytical SE(3) x R^N Jacobians, model specs, and MuJoCo pose safety."""
from __future__ import annotations

import numpy as np

from dex_hand_eye_calib.core.jacobians import (
    compute_normal_jacobian,
    compute_numerical_normal_jacobian,
)
from dex_hand_eye_calib.core.pinhole import look_at_T_cb
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.types import CameraIntrinsics
from dex_hand_eye_calib.models.hand_spec import load_hand_spec
from dex_hand_eye_calib.models.pose_planner import load_pose_library
from dex_hand_eye_calib.models.safety import HandSafetyChecker


def test_analytical_vs_numerical_jacobian_revo3_right() -> None:
    spec = load_hand_spec("revo3_right")
    intr = CameraIntrinsics(width=480, height=360, fx=420.0, fy=420.0, cx=239.5, cy=179.5)
    T_cb = look_at_T_cb(np.array([0.34, -0.05, 0.24]), spec.palm_pivot_base_m, np.array([0.0, 0.0, 1.0]))

    poses = load_pose_library("revo3_right_d405_8", spec)
    q_test = poses[3].q_cad_rad

    with MuJoCoContourEngine(spec, intr) as eng:
        eng.set_camera_from_T_cb(T_cb.R, T_cb.t)
        seg, dep = eng.render_seg_depth(q_test)
        samples = eng.extract_contour_samples(seg, dep, stride=6, include_palm=True)
        assert samples["u"].size > 100
        mask = np.ones(samples["u"].size, dtype=bool)
        J_ana = compute_normal_jacobian(eng, samples, mask, T_cb.R, T_cb.t, include_joints=True)
        J_num = compute_numerical_normal_jacobian(eng, samples, mask, T_cb.R, T_cb.t, q_test)

    max_abs = float(np.max(np.abs(J_ana - J_num)))
    rel_err = float(np.linalg.norm(J_ana - J_num) / max(np.linalg.norm(J_num), 1e-6))
    assert max_abs < 1e-2, f"Max analytical vs numerical Jacobian diff too large: {max_abs}"
    assert rel_err < 1e-4, f"Relative Jacobian diff too large: {rel_err}"


def test_revo3_right_and_left_specs_and_safety() -> None:
    right = load_hand_spec("revo3_right")
    assert right.dof == 21
    checker = HandSafetyChecker(right)
    for preset in ("revo3_right_zeros_24", "revo3_right_d405_8"):
        poses = load_pose_library(preset, right)
        rep = checker.verify_sequence([(p.name, p.q_cad_rad) for p in poses], min_finger_clearance_mm=5.0)
        assert rep.passed, f"Safety failed for {preset}: {rep.issues[:5]}"
        assert rep.min_finger_clearance_mm >= 5.0

    # Verify left hand spec compiles cleanly and classifies palm/fingers
    left = load_hand_spec("revo3_left")
    if left.model_path.is_file():
        m, _, qadr, dadr = left.compile_mujoco()
        assert qadr.size == 21 and dadr.size == 21
        sem = left.classify_geoms(m)
        assert np.any(sem["geom_is_palm"])
        assert np.any(sem["geom_label"] >= 10)
