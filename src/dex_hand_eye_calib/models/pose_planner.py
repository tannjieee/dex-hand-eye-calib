"""Active calibration pose library loader and FOV/collision trajectory planner."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dex_hand_eye_calib.models.hand_spec import BUILTIN_POSES_DIR, HandModelSpec


@dataclass(frozen=True)
class CalibrationPose:
    """Single target posture in canonical CAD joint space."""

    name: str
    split: str                  # "train" | "val"
    q_cad_rad: np.ndarray       # (N,) radians
    description: str = ""


def load_pose_library(name_or_path: str | Path, hand_spec: HandModelSpec) -> list[CalibrationPose]:
    """Load an excitation pose library from a built-in preset name or YAML file."""
    p = Path(name_or_path)
    if not p.is_file():
        cand = BUILTIN_POSES_DIR / f"{name_or_path}.yaml"
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"Pose library not found: {name_or_path} (checked {cand})")

    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    units = str(data.get("units", "deg")).lower()
    poses: list[CalibrationPose] = []
    for entry in data["poses"]:
        vals = np.asarray(entry["q"], dtype=np.float64).reshape(-1)
        if vals.size != hand_spec.dof:
            raise ValueError(
                f"Pose {entry['name']!r} in {p.name} has {vals.size} joints, expected {hand_spec.dof}"
            )
        q_rad = np.deg2rad(vals) if units == "deg" else vals
        poses.append(
            CalibrationPose(
                name=str(entry["name"]),
                split=str(entry.get("split", "train")),
                q_cad_rad=q_rad,
                description=str(entry.get("description", "")),
            )
        )
    return poses
