"""Exact zero-offset (`dq_0`) baking into MuJoCo MJCF assets (joints, differential tendons, actuators)."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def _fmt_floats(vals: list[float] | np.ndarray, precision: int = 6) -> str:
    return " ".join(f"{float(v):.{precision}f}" for v in vals)


def bake_joint_zeros_into_mjcf(
    source_xml_path: str | Path,
    joint_names: tuple[str, ...] | list[str],
    dq_0_rad: np.ndarray,
    target_xml_path: str | Path,
    *,
    standalone: bool = False,
    verify_equivalence: bool = True,
) -> dict[str, Any]:
    """Bake calibrated `dq_0` (`q_true_cad = q_meas_raw + dq_0`) directly into a MuJoCo MJCF XML.

    In the resulting calibrated MJCF, `data.qpos` directly represents raw hardware encoder angles
    `q_meas_raw` and `data.ctrl` directly represents raw actuator commands `q_cmd_raw`, while keeping
    3D forward kinematics (`xpos`, `xquat`) and passive/actuator dynamics (`qfrc_passive`,
    `actuator_force`) mathematically identical to the original CAD MJCF evaluated at `q_meas_raw + dq_0`:

      1. Every calibrated `<joint>` shifts `ref`, `range`, and explicit `springref` by `-dq_0[j]`.
      2. Every `<fixed>` differential tendon shifts `springlength` by `Delta_L = -sum_i coef_i * dq_0[i]`.
      3. Every joint/tendon `<actuator>` with `ctrlrange` shifts `ctrlrange` by `-dq_0[j]` or `Delta_L`.
    """
    src_p = Path(source_xml_path).expanduser().resolve()
    dst_p = Path(target_xml_path).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Source MJCF XML not found: {src_p}")

    dq = np.asarray(dq_0_rad, dtype=np.float64).reshape(len(joint_names))
    dq_map: dict[str, float] = {str(jn): float(val) for jn, val in zip(joint_names, dq)}

    # Compile source MJCF first so we read exact compiled defaults (ref, springref, range, springlength)
    m_src = mujoco.MjModel.from_xml_path(str(src_p))

    tree = ET.parse(src_p)
    root = tree.getroot()
    comp = root.find("compiler")

    if standalone:
        assets_dst = dst_p.parent / "assets"
        assets_dst.mkdir(parents=True, exist_ok=True)
        src_mdir = (src_p.parent / (comp.attrib.get("meshdir", ".") if comp is not None else ".")).resolve()
        src_tdir = (src_p.parent / (comp.attrib.get("texturedir", ".") if comp is not None else ".")).resolve()
        for mesh_el in root.findall(".//mesh"):
            if "file" in mesh_el.attrib:
                rel = mesh_el.attrib["file"].lstrip("./")
                while rel.startswith("../"):
                    rel = rel[3:]
                sf = (src_mdir / mesh_el.attrib["file"]).resolve()
                df = assets_dst / rel
                df.parent.mkdir(parents=True, exist_ok=True)
                if sf.is_file() and sf != df:
                    shutil.copy2(sf, df)
                mesh_el.attrib["file"] = rel
        for tex_el in root.findall(".//texture"):
            if "file" in tex_el.attrib:
                rel = tex_el.attrib["file"].lstrip("./")
                while rel.startswith("../"):
                    rel = rel[3:]
                sf = (src_tdir / tex_el.attrib["file"]).resolve()
                df = assets_dst / rel
                df.parent.mkdir(parents=True, exist_ok=True)
                if sf.is_file() and sf != df:
                    shutil.copy2(sf, df)
                tex_el.attrib["file"] = rel
        if comp is None:
            comp = ET.SubElement(root, "compiler")
        comp.attrib["meshdir"] = "assets"
        comp.attrib["texturedir"] = "assets"
    elif comp is not None and dst_p.parent != src_p.parent:
        # Preserve valid relative meshdir/texturedir when writing calibrated XML to a different folder
        for attr in ("meshdir", "texturedir"):
            if attr in comp.attrib:
                resolved = (src_p.parent / comp.attrib[attr]).resolve()
                comp.attrib[attr] = str(resolved)

    # 1. Transform <joint> elements
    joints_updated = 0
    for j_el in root.findall(".//joint"):
        jname = j_el.attrib.get("name", "")
        if jname not in dq_map:
            continue
        dq_j = dq_map[jname]
        jid = mujoco.mj_name2id(m_src, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            continue
        qadr = int(m_src.jnt_qposadr[jid])
        old_ref = float(m_src.qpos0[qadr])
        old_springref = float(m_src.qpos_spring[qadr])
        j_el.attrib["ref"] = f"{old_ref - dq_j:.6f}"
        j_el.attrib["springref"] = f"{old_springref - dq_j:.6f}"
        if "range" in j_el.attrib or bool(m_src.jnt_limited[jid]):
            r_lo, r_hi = float(m_src.jnt_range[jid, 0]), float(m_src.jnt_range[jid, 1])
            j_el.attrib["range"] = _fmt_floats([r_lo - dq_j, r_hi - dq_j])
        joints_updated += 1

    # 2. Transform <tendon>/<fixed> differential tendons
    tendon_delta_map: dict[str, float] = {}
    for fixed_el in root.findall(".//tendon/fixed"):
        tname = fixed_el.attrib.get("name", "")
        delta_L = 0.0
        touched = False
        for term_el in fixed_el.findall("joint"):
            jn = term_el.attrib.get("joint", "")
            coef = float(term_el.attrib.get("coef", "0.0"))
            if jn in dq_map:
                delta_L += coef * (-dq_map[jn])
                touched = True
        if touched:
            tid = mujoco.mj_name2id(m_src, mujoco.mjtObj.mjOBJ_TENDON, tname) if tname else -1
            if "springlength" in fixed_el.attrib:
                parts = [float(x) for x in fixed_el.attrib["springlength"].split()]
                fixed_el.attrib["springlength"] = _fmt_floats([p + delta_L for p in parts])
            elif tid >= 0:
                sl = m_src.tendon_lengthspring[tid]
                if sl[0] == sl[1]:
                    fixed_el.attrib["springlength"] = f"{float(sl[0]) + delta_L:.6f}"
                else:
                    fixed_el.attrib["springlength"] = _fmt_floats([sl[0] + delta_L, sl[1] + delta_L])
            if tname:
                tendon_delta_map[tname] = delta_L

    # 3. Transform <actuator> ctrlrange attributes
    actuators_updated = 0
    act_parent = root.find("actuator")
    if act_parent is not None:
        for act_el in list(act_parent):
            shift = None
            if "joint" in act_el.attrib and act_el.attrib["joint"] in dq_map:
                shift = -dq_map[act_el.attrib["joint"]]
            elif "tendon" in act_el.attrib and act_el.attrib["tendon"] in tendon_delta_map:
                shift = tendon_delta_map[act_el.attrib["tendon"]]
            if shift is not None and "ctrlrange" in act_el.attrib:
                lo, hi = [float(x) for x in act_el.attrib["ctrlrange"].split()]
                act_el.attrib["ctrlrange"] = _fmt_floats([lo + shift, hi + shift])
                actuators_updated += 1

    dst_p.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(dst_p, encoding="utf-8", xml_declaration=True)

    summary: dict[str, Any] = {
        "source_xml": str(src_p),
        "target_xml": str(dst_p),
        "joints_updated": joints_updated,
        "tendons_updated": len(tendon_delta_map),
        "actuators_updated": actuators_updated,
        "standalone": bool(standalone),
    }
    if verify_equivalence:
        eq = verify_baked_mjcf_equivalence(src_p, dst_p, joint_names, dq)
        summary["equivalence_check"] = eq
        if not eq["passed"]:
            raise RuntimeError(f"Baked MJCF equivalence verification failed: {eq}")
    return summary


def verify_baked_mjcf_equivalence(
    cad_xml_path: str | Path,
    calibrated_xml_path: str | Path,
    joint_names: tuple[str, ...] | list[str],
    dq_0_rad: np.ndarray,
    *,
    num_test_states: int = 8,
    tol: float = 5e-5,
) -> dict[str, Any]:
    """Verify that `calibrated_xml(q_meas)` matches `cad_xml(q_meas + dq_0)` across FK and dynamics."""
    m_cad = mujoco.MjModel.from_xml_path(str(cad_xml_path))
    d_cad = mujoco.MjData(m_cad)
    m_cal = mujoco.MjModel.from_xml_path(str(calibrated_xml_path))
    d_cal = mujoco.MjData(m_cal)

    dq = np.asarray(dq_0_rad, dtype=np.float64).reshape(len(joint_names))
    qadr_cad = np.array([int(m_cad.jnt_qposadr[mujoco.mj_name2id(m_cad, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    qadr_cal = np.array([int(m_cal.jnt_qposadr[mujoco.mj_name2id(m_cal, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])

    # Build actuator command shift vector
    ctrl_shift = np.zeros(m_cad.nu, dtype=np.float64)
    dq_map = {str(jn): float(v) for jn, v in zip(joint_names, dq)}
    for iu in range(m_cad.nu):
        trntype = int(m_cad.actuator_trntype[iu])
        trnid = int(m_cad.actuator_trnid[iu, 0])
        if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
            jn = mujoco.mj_id2name(m_cad, mujoco.mjtObj.mjOBJ_JOINT, trnid) or ""
            if jn in dq_map:
                ctrl_shift[iu] = -dq_map[jn]
        elif trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
            # Sum tendon wrap coefficients * (-dq_0)
            adr = int(m_cad.tendon_adr[trnid])
            num = int(m_cad.tendon_num[trnid])
            delta_L = 0.0
            for w_idx in range(adr, adr + num):
                if int(m_cad.wrap_type[w_idx]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
                    jid = int(m_cad.wrap_objid[w_idx])
                    jn = mujoco.mj_id2name(m_cad, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                    if jn in dq_map:
                        delta_L += float(m_cad.wrap_prm[w_idx]) * (-dq_map[jn])
            ctrl_shift[iu] = delta_L

    rng = np.random.default_rng(2026)
    max_xpos_err_m = 0.0
    max_passive_err = 0.0
    max_act_err = 0.0

    for _ in range(num_test_states):
        d_cad.qpos[:] = m_cad.qpos0
        d_cal.qpos[:] = m_cal.qpos0
        # Sample interior CAD angles within joint limits so neither hits boundary clamp discrepancies
        lo = m_cad.jnt_range[np.array([mujoco.mj_name2id(m_cad, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in joint_names]), 0]
        hi = m_cad.jnt_range[np.array([mujoco.mj_name2id(m_cad, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in joint_names]), 1]
        q_cad = rng.uniform(lo + 0.12 * (hi - lo), hi - 0.12 * (hi - lo))
        qvel = rng.uniform(-0.5, 0.5, size=m_cad.nv)

        d_cad.qpos[qadr_cad] = q_cad
        d_cal.qpos[qadr_cal] = q_cad - dq
        d_cad.qvel[:] = qvel
        d_cal.qvel[:] = qvel

        if m_cad.nu > 0:
            c_lo = m_cad.actuator_ctrlrange[:, 0]
            c_hi = m_cad.actuator_ctrlrange[:, 1]
            ctrl_cad = rng.uniform(c_lo + 0.1 * (c_hi - c_lo), c_hi - 0.1 * (c_hi - c_lo))
            d_cad.ctrl[:] = ctrl_cad
            d_cal.ctrl[:] = ctrl_cad + ctrl_shift

        mujoco.mj_forward(m_cad, d_cad)
        mujoco.mj_forward(m_cal, d_cal)

        max_xpos_err_m = max(max_xpos_err_m, float(np.max(np.abs(d_cad.xpos - d_cal.xpos))))
        max_passive_err = max(max_passive_err, float(np.max(np.abs(d_cad.qfrc_passive - d_cal.qfrc_passive))))
        if m_cad.nu > 0:
            max_act_err = max(max_act_err, float(np.max(np.abs(d_cad.actuator_force - d_cal.actuator_force))))

    passed = (max_xpos_err_m <= tol) and (max_passive_err <= tol * 10.0) and (max_act_err <= tol * 50.0)
    return {
        "passed": bool(passed),
        "max_xpos_err_m": float(max_xpos_err_m),
        "max_qfrc_passive_err": float(max_passive_err),
        "max_actuator_force_err": float(max_act_err),
    }
