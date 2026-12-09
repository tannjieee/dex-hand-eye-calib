"""Backward-compatible atomic exporters for pen_spin YAML and reorientation d405_extrinsics.json."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from dex_hand_eye_calib.core.types import CalibrationResult
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def _backup_if_exists(path: Path) -> Path | None:
    if not path.is_file():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_name(f"{path.name}.bak_{ts}")
    shutil.copy2(path, bak)
    return bak


def export_to_reorientation_extrinsics_json(
    result: CalibrationResult,
    target_json: str | Path,
    *,
    method_tag: str = "dex_hand_eye_calib_contour_irls",
) -> Path | None:
    """Atomically update a reorientation `d405_extrinsics.json` file with automatic backup."""
    p = Path(target_json).expanduser().resolve()
    bak = _backup_if_exists(p)
    payload = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"transforms": {"T_base_camera": {}}}
    payload.setdefault("transforms", {}).setdefault("T_base_camera", {})["matrix"] = (
        result.T_base_camera.as_matrix().tolist()
    )
    payload.setdefault("source", {})["status"] = method_tag
    payload["dex_hand_eye_calib"] = {
        "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": result.mode.value,
        "train_after": {k: v for k, v in result.train_after.items() if k != "per_pose"},
        "val_after": None if result.val_after is None else {k: v for k, v in result.val_after.items() if k != "per_pose"},
        "observability": result.observability.to_dict(),
        "backup_file": str(bak) if bak else None,
    }
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    return bak


def export_to_pen_spin_joint_zeros_yaml(
    result: CalibrationResult,
    hand_spec: HandModelSpec,
    target_yaml: str | Path,
) -> Path | None:
    """Atomically export `revo3_joint_zeros.yaml` compatible with pen_spin `revo3_driver.py`."""
    p = Path(target_yaml).expanduser().resolve()
    bak = _backup_if_exists(p)
    dq_hw_rad = hand_spec.canonical_raw_to_hw(result.dq_0_rad)
    dq_hw_deg = np.rad2deg(dq_hw_rad)

    payload = {
        "hand_serial": result.metadata.get("hand_serial", "unknown"),
        "hand_side": hand_spec.side.capitalize(),
        "revo3_model": str(hand_spec.model_path),
        "calibrated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sign_convention": "q_true_cad = q_meas_encoder + dq_0  (at CAD zero, raw encoder reads q_meas = -dq_0; command q_cmd = q_des - dq_0)",
        "metrics": {
            "num_train_poses": result.metadata.get("num_train_poses", 0),
            "num_val_poses": result.metadata.get("num_val_poses", 0),
            "extrinsics_delta_pos_mm": result.delta_ext_pos_mm,
            "extrinsics_delta_rot_deg": result.delta_ext_rot_deg,
            "train_before": {k: v for k, v in result.train_before.items() if k != "per_pose"},
            "train_after": {k: v for k, v in result.train_after.items() if k != "per_pose"},
            "val_before": None if result.val_before is None else {k: v for k, v in result.val_before.items() if k != "per_pose"},
            "val_after": None if result.val_after is None else {k: v for k, v in result.val_after.items() if k != "per_pose"},
        },
        "joint_zero_offsets_policy_order": {
            "joint_names": list(result.joint_names),
            "dq_0_deg": [round(float(v), 3) for v in result.dq_0_deg],
            "dq_0_rad": [round(float(v), 6) for v in result.dq_0_rad],
            "dq_0_std_deg": [round(float(v), 3) for v in result.dq_0_std_deg],
            "q_meas_at_cad_zero_deg": [round(float(-v), 3) for v in result.dq_0_deg],
        },
        "joint_zero_offsets_sdk_order": {
            "joint_names": list(hand_spec.hw_joint_names or result.joint_names),
            "dq_0_deg": [round(float(v), 3) for v in dq_hw_deg],
            "q_meas_at_cad_zero_deg": [round(float(-v), 3) for v in dq_hw_deg],
        },
        "refined_extrinsics": {
            "T_cam_hand": result.T_camera_base.to_dict(),
            "T_hand_cam": result.T_base_camera.to_dict(),
        },
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return bak
