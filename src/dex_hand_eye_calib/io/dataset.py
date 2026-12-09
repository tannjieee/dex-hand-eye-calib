"""Standardized calibration dataset I/O and cross-project extrinsics/joint-zero loaders."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.types import CameraIntrinsics, FrameBundle, PoseObservation, SE3Transform
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def load_extrinsics_any(path: str | Path) -> SE3Transform:
    """Load T_base_camera (camera -> hand base) from unified YAML/JSON, pen_spin YAML, or reorientation JSON."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Extrinsics file not found: {p}")
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)

    if "T_base_camera" in data:
        blk = data["T_base_camera"]
        return SE3Transform.from_dict(blk) if isinstance(blk, dict) else SE3Transform.from_matrix(blk)
    if "transforms" in data and "T_base_camera" in data["transforms"]:
        return SE3Transform.from_dict(data["transforms"]["T_base_camera"])
    if "T_wrist_depth_optical" in data:
        return SE3Transform.from_matrix(data["T_wrist_depth_optical"])
    if "T_hand_cam" in data:
        return SE3Transform.from_dict(data["T_hand_cam"])
    if "refined_extrinsics" in data and "T_hand_cam" in data["refined_extrinsics"]:
        return SE3Transform.from_dict(data["refined_extrinsics"]["T_hand_cam"])
    if "T_cam_hand" in data:
        return SE3Transform.from_dict(data["T_cam_hand"]).inverse()
    raise ValueError(f"Unrecognized extrinsics schema in {p} (top keys: {list(data.keys())})")


def load_joint_zeros_any(path: str | Path, hand_spec: HandModelSpec) -> tuple[np.ndarray, dict[str, Any]]:
    """Load dq_0_rad (q_true_cad = q_meas_raw + dq_0) in hand_spec canonical joint order."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Joint zeros file not found: {p}")
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)

    if "joint_zero_offsets_canonical" in data:
        blk = data["joint_zero_offsets_canonical"]
    elif "joint_zero_offsets_policy_order" in data:
        blk = data["joint_zero_offsets_policy_order"]
    elif "dq_0_rad" in data:
        blk = data
    else:
        raise ValueError(f"No joint zero offsets block found in {p}")

    names = tuple(blk.get("joint_names", hand_spec.canonical_joint_names))
    if "dq_0_rad" in blk:
        vals = np.asarray(blk["dq_0_rad"], dtype=np.float64)
    elif "dq_0_deg" in blk:
        vals = np.deg2rad(np.asarray(blk["dq_0_deg"], dtype=np.float64))
    else:
        raise ValueError(f"Missing dq_0_rad / dq_0_deg in {p}")

    # Reorder by joint name if order differs
    if names != hand_spec.canonical_joint_names:
        name_to_val = dict(zip(names, vals))
        dq = np.array([name_to_val[jn] for jn in hand_spec.canonical_joint_names], dtype=np.float64)
    else:
        dq = vals.copy()
    return dq, {"path": str(p), "hand_serial": data.get("hand_serial", ""), "calibrated_at": data.get("calibrated_at", "")}


def load_camera_intrinsics_from_yaml(path: str | Path) -> CameraIntrinsics:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    roi = cfg.get("roi", {})
    sensor = cfg.get("sensor", {})
    intr = cfg["intrinsics"]
    dist = cfg.get("distortion", {})
    ox = int(roi.get("offset_x", 0))
    oy = int(roi.get("offset_y", 0))
    w = int(roi.get("width", sensor.get("full_width", intr.get("width", 1440))))
    h = int(roi.get("height", sensor.get("full_height", intr.get("height", 1080))))
    return CameraIntrinsics(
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


def save_dataset(
    out_dir: str | Path,
    observations: list[PoseObservation],
    hand_spec: HandModelSpec,
    *,
    camera_info: dict[str, Any] | None = None,
    hand_info: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save synchronized images, optional depth maps, and dataset.json manifest."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not observations:
        raise ValueError("Cannot save empty observation list.")

    records: list[dict[str, Any]] = []
    for obs in observations:
        img_name = f"pose_{obs.name}.png"
        if obs.frame.rgb is not None:
            cv2.imwrite(str(out / img_name), cv2.cvtColor(obs.frame.rgb, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(str(out / img_name), obs.frame.gray)

        depth_name = None
        if obs.frame.depth_m is not None:
            depth_name = f"depth_{obs.name}.png"
            # Store metric depth in 0.1 mm uint16 units (0..6.5535 m)
            d_u16 = np.clip(np.round(np.nan_to_num(obs.frame.depth_m, nan=0.0) * 10000.0), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(out / depth_name), d_u16)

        rec: dict[str, Any] = {
            "name": obs.name,
            "split": obs.split,
            "image": img_name,
            "q_meas_raw_rad": [round(float(v), 6) for v in obs.q_meas_raw_rad],
            "mean_luma": round(float(obs.frame.gray.mean()), 2),
        }
        if depth_name is not None:
            rec["depth_u16_0p1mm"] = depth_name
        if obs.q_cmd_cad_rad is not None:
            rec["q_cmd_cad_rad"] = [round(float(v), 6) for v in obs.q_cmd_cad_rad]
        if obs.meta:
            rec["meta"] = obs.meta
        records.append(rec)

    first_frame = observations[0].frame
    payload: dict[str, Any] = {
        "schema_version": 1,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "hand_spec": hand_spec.name,
        "hand_side": hand_spec.side,
        "base_frame": hand_spec.base_frame,
        "canonical_joint_names": list(hand_spec.canonical_joint_names),
        "optical_frame": first_frame.optical_frame,
        "intrinsics": first_frame.intrinsics.to_dict(),
        "camera_info": camera_info or {},
        "hand_info": hand_info or {},
        "poses": records,
    }
    if extra_meta:
        payload.update(extra_meta)

    ds_path = out / "dataset.json"
    ds_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ds_path


def load_dataset(
    data_dir: str | Path,
    hand_spec: HandModelSpec,
    *,
    camera_config: str | Path | None = None,
) -> tuple[list[PoseObservation], dict[str, Any]]:
    """Load unified dataset.json OR legacy pen_spin / reorientation calibration datasets."""
    d = Path(data_dir).expanduser().resolve()
    ds_path = d / "dataset.json" if d.is_dir() else d
    if not ds_path.is_file():
        raise FileNotFoundError(f"dataset.json not found: {ds_path}")
    base_dir = ds_path.parent
    meta = json.loads(ds_path.read_text(encoding="utf-8"))

    # Resolve camera intrinsics
    intr: CameraIntrinsics | None = None
    if camera_config is not None:
        cfg_tmp = yaml.safe_load(Path(camera_config).read_text(encoding="utf-8"))
        if isinstance(cfg_tmp, dict) and "intrinsics" in cfg_tmp:
            intr = load_camera_intrinsics_from_yaml(camera_config)
    if intr is None and "intrinsics" in meta and isinstance(meta["intrinsics"], dict):
        intr = CameraIntrinsics.from_dict(meta["intrinsics"])
    elif intr is None and "K_full" in meta:
        K = np.asarray(meta["K_full"], dtype=np.float64)
        first_img = cv2.imread(str(base_dir / meta["poses"][0]["image"]), cv2.IMREAD_UNCHANGED)
        h, w = first_img.shape[:2]
        crop = meta.get("crop_xywh")
        intr = CameraIntrinsics(
            width=w, height=h, fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
            crop_xywh=tuple(int(v) for v in crop) if crop else None,
        )
    if intr is None:
        raise ValueError(
            f"Dataset {ds_path} has no embedded intrinsics (legacy pen_spin format); pass --camera-config."
        )

    optical_frame = str(meta.get("optical_frame", "camera_optical_frame"))
    obs_list: list[PoseObservation] = []

    for rec in meta["poses"]:
        img_path = base_dir / rec["image"]
        raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Missing image in dataset: {img_path}")
        if raw.ndim == 2:
            gray = raw
            rgb = None
        else:
            rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        depth_m = None
        if "depth_u16_0p1mm" in rec and rec["depth_u16_0p1mm"]:
            dp = base_dir / rec["depth_u16_0p1mm"]
            if dp.is_file():
                d_u16 = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                if d_u16 is not None:
                    depth_m = d_u16.astype(np.float32) * 1e-4

        if "q_meas_raw_rad" in rec:
            q_meas = np.asarray(rec["q_meas_raw_rad"], dtype=np.float64)
        elif "q_meas_policy_rad" in rec:
            q_meas = np.asarray(rec["q_meas_policy_rad"], dtype=np.float64)
        else:
            raise KeyError(f"Pose {rec['name']!r} missing q_meas_raw_rad / q_meas_policy_rad")

        q_cmd = None
        for key in ("q_cmd_cad_rad", "q_des_cad_rad", "q_cmd_policy_rad"):
            if key in rec and rec[key] is not None:
                q_cmd = np.asarray(rec[key], dtype=np.float64)
                break

        if q_meas.size != hand_spec.dof:
            raise ValueError(f"Pose {rec['name']!r} has {q_meas.size} joints, expected {hand_spec.dof}")

        frame = FrameBundle(
            gray=gray,
            rgb=rgb,
            depth_m=depth_m,
            intrinsics=intr,
            optical_frame=optical_frame,
        )
        obs_list.append(
            PoseObservation(
                name=str(rec["name"]),
                split=str(rec.get("split", "train")),
                frame=frame,
                q_meas_raw_rad=q_meas,
                q_cmd_cad_rad=q_cmd,
                meta={k: v for k, v in rec.items() if k not in ("name", "split", "image", "q_meas_raw_rad", "q_meas_policy_rad")},
            )
        )
    return obs_list, meta
