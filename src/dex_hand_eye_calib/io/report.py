"""Visual CAD overlay renderer, before/after comparison grids, and YAML/JSON report exporters."""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import shutil
from typing import Any

import cv2
import numpy as np
import yaml

from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.types import CalibrationResult, FrameBundle, PoseObservation, SE3Transform
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def render_overlay_bgr(
    engine: MuJoCoContourEngine,
    frame_ideal: FrameBundle,
    q_meas_raw_rad: np.ndarray,
    dq_0_rad: np.ndarray,
    T_bc_cur: SE3Transform,
    *,
    T_bc_ref: SE3Transform | None = None,
    dq_0_ref_rad: np.ndarray | None = None,
    use_zero_corr: bool = True,
    show_palm_matte: bool = True,
    show_seams: bool = True,
    show_3d_blend: bool = False,
    show_axes: bool = True,
    show_tips: bool = True,
    crop_xywh: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Render high-contrast MuJoCo CAD silhouettes, directed material seams, and axes onto frame."""
    if frame_ideal.rgb is not None:
        vis = cv2.cvtColor(frame_ideal.rgb, cv2.COLOR_RGB2BGR)
    else:
        vis = cv2.cvtColor(frame_ideal.gray, cv2.COLOR_GRAY2BGR)

    k3 = np.ones((3, 3), np.uint8)
    q_eff = q_meas_raw_rad + (dq_0_rad if use_zero_corr else 0.0)

    # Optional BEFORE / baseline contour in red-orange
    if T_bc_ref is not None:
        T_cb_ref = T_bc_ref.inverse()
        engine.set_camera_from_T_cb(T_cb_ref.R, T_cb_ref.t)
        q_ref = q_meas_raw_rad + (np.zeros_like(dq_0_rad) if dq_0_ref_rad is None else dq_0_ref_rad)
        seg_r, _ = engine.render_seg_depth(q_ref)
        lbl_r = np.where((seg_r >= 0) & (seg_r < engine.m.ngeom), engine.geom_label[np.maximum(seg_r, 0)], -1)
        m_r = (lbl_r > 0).astype(np.uint8)
        bdy_r = (m_r - cv2.erode(m_r, k3)) > 0
        vis[bdy_r] = (30, 70, 255)  # Red-orange: baseline

    T_cb = T_bc_cur.inverse()
    engine.set_camera_from_T_cb(T_cb.R, T_cb.t)
    seg, _ = engine.render_seg_depth(q_eff)
    lbl = np.where((seg >= 0) & (seg < engine.m.ngeom), engine.geom_label[np.maximum(seg, 0)], -1)
    valid_hand = lbl > 0

    if show_3d_blend and engine.r_rgb is not None:
        cad_rgb = engine.render_rgb(q_eff)
        if cad_rgb is not None:
            cad_bgr = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2BGR)
            vis[valid_hand] = (
                (vis[valid_hand].astype(np.uint16) * 175 + cad_bgr[valid_hand].astype(np.uint16) * 80) >> 8
            ).astype(np.uint8)

    if show_seams:
        for ul, is_matte in engine.label_is_matte.items():
            if ul >= 10 and is_matte:
                mr = (lbl == ul).astype(np.uint8)
                if np.any(mr):
                    bdy_s = (mr - cv2.erode(mr, k3)) > 0
                    vis[bdy_s] = (255, 165, 60)  # Sky-blue matte seams

    if show_palm_matte:
        mp = (lbl == 1).astype(np.uint8)
        if np.any(mp):
            bdy_p = (mp - cv2.erode(mp, k3)) > 0
            vis[bdy_p] = (40, 240, 80)  # Emerald green palm matte pad

    m_h = valid_hand.astype(np.uint8)
    bdy_h = (m_h - cv2.erode(m_h, k3)) > 0
    fing_mask = (lbl >= 10).astype(np.uint8)
    bdy_f = (fing_mask - cv2.erode(fing_mask, k3)) > 0
    out_color = (255, 255, 0) if use_zero_corr else (80, 90, 255)  # Cyan if corrected, coral if raw
    vis[bdy_h | bdy_f] = out_color

    if show_tips and engine.tip_site_ids:
        for sid in engine.tip_site_ids:
            pc = T_cb.R @ engine.d.site_xpos[sid] + T_cb.t
            if pc[2] > 0.04:
                uu = int(round(engine.fx * pc[0] / pc[2] + engine.cx))
                vv = int(round(engine.fy * pc[1] / pc[2] + engine.cy))
                if 4 <= uu < engine.w - 4 and 4 <= vv < engine.h - 4:
                    cv2.circle(vis, (uu, vv), 4, (0, 230, 255), -1, cv2.LINE_AA)
                    cv2.circle(vis, (uu, vv), 5, (15, 23, 42), 1, cv2.LINE_AA)

    if show_axes:
        piv = engine.hand_spec.palm_pivot_base_m
        pts_b = piv[None, :] + np.vstack([np.zeros(3), np.eye(3) * 0.035])
        pts_c = pts_b @ T_cb.R.T + T_cb.t
        if np.all(pts_c[:, 2] > 0.02):
            uv = pts_c @ engine.K_ideal.T
            uv = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
            org = tuple(uv[0])
            for idx, (col, ax_name) in enumerate([((60, 60, 255), "+X"), ((80, 240, 80), "+Y"), ((255, 160, 60), "+Z")], 1):
                end = tuple(uv[idx])
                cv2.arrowedLine(vis, org, end, (15, 15, 15), 4, cv2.LINE_AA, tipLength=0.18)
                cv2.arrowedLine(vis, org, end, col, 2, cv2.LINE_AA, tipLength=0.18)
                cv2.putText(vis, ax_name, (end[0] + 4, end[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            cv2.circle(vis, org, 4, (255, 255, 255), -1, cv2.LINE_AA)

    if crop_xywh is not None:
        cx, cy, cw, ch = crop_xywh
        cv2.rectangle(vis, (cx, cy), (cx + cw - 1, cy + ch - 1), (140, 160, 175), 1)
    return vis


def generate_before_after_grids(
    engine: MuJoCoContourEngine,
    rect_observations: list[PoseObservation],
    out_dir: Path,
    T_bc_init: SE3Transform,
    dq_init_rad: np.ndarray,
    T_bc_opt: SE3Transform,
    dq_opt_rad: np.ndarray,
    *,
    tile_w: int = 520,
) -> dict[str, Path]:
    """Generate cropped before (red) vs after (cyan/green) visual verification contact sheets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Compute tight bounding box across rendered poses
    h, w = engine.h, engine.w
    ymin, ymax, xmin, xmax = h, 0, w, 0
    T_cb = T_bc_opt.inverse()
    engine.set_camera_from_T_cb(T_cb.R, T_cb.t)
    for obs in rect_observations[: min(len(rect_observations), 8)]:
        seg, _ = engine.render_seg_depth(obs.q_meas_raw_rad + dq_opt_rad)
        ys, xs = np.where(seg >= 0)
        if ys.size:
            ymin = min(ymin, int(ys.min()))
            ymax = max(ymax, int(ys.max()))
            xmin = min(xmin, int(xs.min()))
            xmax = max(xmax, int(xs.max()))
    if ymax <= ymin or xmax <= xmin:
        ymin, ymax, xmin, xmax = 0, h, 0, w
    else:
        pad = int(round(0.08 * max(h, w)))
        ymin, ymax = max(0, ymin - pad), min(h, ymax + pad)
        xmin, xmax = max(0, xmin - pad), min(w, xmax + pad)

    crop_h, crop_w = max(1, ymax - ymin), max(1, xmax - xmin)
    tile_h = max(120, int(round(tile_w * crop_h / crop_w)))

    def _make_tile(obs: PoseObservation) -> np.ndarray:
        vis = render_overlay_bgr(
            engine, obs.frame, obs.q_meas_raw_rad, dq_opt_rad, T_bc_opt,
            T_bc_ref=T_bc_init, dq_0_ref_rad=dq_init_rad,
            use_zero_corr=True, show_axes=False, show_tips=False,
        )
        crop = vis[ymin:ymax, xmin:xmax].copy()
        resized = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, 0), (tile_w, 48), (15, 23, 42), -1)
        cv2.putText(
            resized, f"{obs.name} [{obs.split}]", (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            resized, "Red=Before  Cyan=After  Green=PalmPad", (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 245, 255), 1, cv2.LINE_AA,
        )
        return resized

    def _assemble_grid(tiles: list[np.ndarray], max_cols: int = 4) -> np.ndarray:
        cols = min(max_cols, max(1, len(tiles)))
        rows = math.ceil(len(tiles) / cols)
        blank = np.full_like(tiles[0], 20)
        padded = tiles + [blank] * (rows * cols - len(tiles))
        return np.vstack([np.hstack(padded[r * cols : (r + 1) * cols]) for r in range(rows)])

    # Pick up to 8 representative poses across train & val
    step = max(1, len(rect_observations) // 8)
    picked = rect_observations[::step][:8]
    main_grid = _assemble_grid([_make_tile(o) for o in picked], max_cols=4)
    main_path = out_dir / "before_after_grid.png"
    cv2.imwrite(str(main_path), main_grid)
    paths: dict[str, Path] = {"before_after_grid": main_path}

    val_obs = [o for o in rect_observations if o.split == "val"]
    if val_obs:
        val_grid = _assemble_grid([_make_tile(o) for o in val_obs[:8]], max_cols=2 if len(val_obs) <= 4 else 4)
        val_path = out_dir / "holdout_val_grid.png"
        cv2.imwrite(str(val_path), val_grid)
        paths["holdout_val_grid"] = val_path
    return paths


def format_summary_table(result: CalibrationResult, hand_spec: HandModelSpec) -> str:
    """Format a human-readable console summary of calibration accuracy & observability."""
    lines = [
        "=" * 94,
        f"Hand-Eye & Joint-Zero Calibration Summary | mode={result.mode.value} | hand={hand_spec.name}",
        f"  Extrinsics delta vs init : dpos={result.delta_ext_pos_mm:.2f} mm, drot={result.delta_ext_rot_deg:.3f} deg",
        f"  T_base_camera pos [m]    : {np.round(result.T_base_camera.t, 6).tolist()}",
        f"  T_base_camera quat wxyz  : {np.round(result.T_base_camera.quat_wxyz(), 6).tolist()}",
        f"  TRAIN ({result.metadata.get('num_train_poses', 0):2d} poses) : "
        f"palm {result.train_before.get('palm_med_px', -1):.2f}->{result.train_after.get('palm_med_px', -1):.2f} px | "
        f"fing med {result.train_before.get('fing_med_px', -1):.2f}->{result.train_after.get('fing_med_px', -1):.2f} px | "
        f"mean {result.train_before.get('fing_mean_px', -1):.2f}->{result.train_after.get('fing_mean_px', -1):.2f} px",
    ]
    if result.val_before and result.val_after:
        lines.append(
            f"  VAL   ({result.metadata.get('num_val_poses', 0):2d} poses) : "
            f"palm {result.val_before.get('palm_med_px', -1):.2f}->{result.val_after.get('palm_med_px', -1):.2f} px | "
            f"fing med {result.val_before.get('fing_med_px', -1):.2f}->{result.val_after.get('fing_med_px', -1):.2f} px | "
            f"mean {result.val_before.get('fing_mean_px', -1):.2f}->{result.val_after.get('fing_mean_px', -1):.2f} px"
        )
    obs = result.observability
    lines.append(
        f"  Observability            : cond(H_palm)={obs.palm_ext_condition_number:.1f} | "
        f"cond(H_ext)={obs.full_ext_condition_number:.1f} | "
        f"cond(H_q_schur)={obs.joint_schur_condition_number:.1f} | "
        f"ext_std_mm={[round(v, 2) for v in obs.ext_std_pos_mm]}"
    )
    if obs.under_observed_joints:
        lines.append(f"  WARNING under-observed   : {obs.under_observed_joints}")

    if result.mode.value != "extrinsics_only":
        lines.append("")
        lines.append(f"  {'Joint (canonical)':26s} | {'dq_0 (deg)':>10s} | {'±std':>6s} | {'q_raw@0':>8s} | {'rho_ext':>7s} | {'info':>8s}")
        lines.append("  " + "-" * 78)
        for j, jname in enumerate(result.joint_names):
            lines.append(
                f"  {jname:26s} | {result.dq_0_deg[j]:+10.3f} | ±{result.dq_0_std_deg[j]:5.2f} | "
                f"{-result.dq_0_deg[j]:+8.3f} | {obs.joint_ext_coupling_ratio[j]:7.3f} | "
                f"{obs.joint_effective_info[j]:8.1f}"
            )
    lines.append("=" * 94)
    return "\n".join(lines)


def save_calibration_report(
    out_dir: str | Path,
    result: CalibrationResult,
    hand_spec: HandModelSpec,
    *,
    overlay_paths: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Write standardized calibration_result.yaml and calibration_result.json."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    dq_hw_rad = hand_spec.canonical_raw_to_hw(result.dq_0_rad)
    dq_hw_deg = np.rad2deg(dq_hw_rad)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "calibrated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": result.mode.value,
        "hand": {
            "name": hand_spec.name,
            "side": hand_spec.side,
            "base_frame": hand_spec.base_frame,
            "model_path": str(hand_spec.model_path),
            "model_sha256": hand_spec.model_sha256(),
            "dof": hand_spec.dof,
        },
        "sign_convention": {
            "formula": "q_true_cad = signs * q_hw_raw[hw_to_canon] + dq_0_rad",
            "command_formula": "q_cmd_raw_canon = q_des_cad - dq_0_rad",
            "hw_sdk_offset_note": "offsets_hw_sdk_rad = -dq_0_hw_rad (equals raw encoder reading at CAD zero; for reorientation JointMap)",
        },
        "T_base_camera": result.T_base_camera.to_dict(),
        "T_camera_base": result.T_camera_base.to_dict(),
        "joint_zero_offsets_canonical": {
            "joint_names": list(result.joint_names),
            "dq_0_deg": [round(float(v), 4) for v in result.dq_0_deg],
            "dq_0_rad": [round(float(v), 6) for v in result.dq_0_rad],
            "dq_0_std_deg": [round(float(v), 4) for v in result.dq_0_std_deg],
            "q_meas_at_cad_zero_deg": [round(float(-v), 4) for v in result.dq_0_deg],
        },
        "joint_zero_offsets_hw_order": {
            "joint_names": list(hand_spec.hw_joint_names or result.joint_names),
            "dq_0_deg": [round(float(v), 4) for v in dq_hw_deg],
            "dq_0_rad": [round(float(v), 6) for v in dq_hw_rad],
            "offsets_hw_sdk_rad": [round(float(-v), 6) for v in dq_hw_rad],
        },
        "metrics": {
            "delta_ext_pos_mm": result.delta_ext_pos_mm,
            "delta_ext_rot_deg": result.delta_ext_rot_deg,
            "train_before": {k: v for k, v in result.train_before.items() if k != "per_pose"},
            "train_after": {k: v for k, v in result.train_after.items() if k != "per_pose"},
            "val_before": None if result.val_before is None else {k: v for k, v in result.val_before.items() if k != "per_pose"},
            "val_after": None if result.val_after is None else {k: v for k, v in result.val_after.items() if k != "per_pose"},
            "ablations": result.ablations,
            "repeatability": result.repeatability,
        },
        "observability": result.observability.to_dict(),
        "overlays": {k: str(v) for k, v in (overlay_paths or {}).items()},
        "metadata": result.metadata,
    }

    yaml_path = out / "calibration_result.yaml"
    json_path = out / "calibration_result.json"
    for p in (yaml_path, json_path):
        if p.is_file():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(p, p.with_name(f"{p.name}.bak_{ts}"))

    header = (
        f"# dex_hand_eye_calib result ({result.mode.value})\n"
        f"# Hand: {hand_spec.name} ({hand_spec.base_frame}) | Train fing med: "
        f"{result.train_before.get('fing_med_px', -1):.2f} -> {result.train_after.get('fing_med_px', -1):.2f} px\n"
    )
    yaml_path.write_text(header + yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"yaml": yaml_path, "json": json_path}
