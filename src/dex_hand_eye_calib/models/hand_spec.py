"""Model-agnostic dexterous hand kinematic, visual, and semantic specification (MJCF / URDF)."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from typing import Any

import mujoco
import numpy as np
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
BUILTIN_HANDS_DIR = PACKAGE_ROOT / "configs" / "hands"
BUILTIN_POSES_DIR = PACKAGE_ROOT / "configs" / "poses"
BUILTIN_CAMERAS_DIR = PACKAGE_ROOT / "configs" / "cameras"


@dataclass
class SemanticGeomRules:
    """Declarative regex/name rules mapping MJCF/URDF geoms to physical contour roles."""

    visual_geom_groups: tuple[int, ...] = (2,)
    excluded_body_patterns: tuple[str, ...] = (r".*_hand_base_link$",)
    palm_body_patterns: tuple[str, ...] = (r".*palm.*", r".*_hand_base_link$")
    palm_matte_body_patterns: tuple[str, ...] = (r".*palm_rubber.*", r".*palm_touch.*")
    finger_matte_body_patterns: tuple[str, ...] = (r".*rubber.*", r".*touch.*")
    finger_matte_geom_patterns: tuple[str, ...] = (r".*DIP_link.*visual_0$", r".*silicone.*")
    # Polarity of matte -> shell flush seam (+1: dark matte -> bright metal/PC; -1: bright -> dark; 0: unsigned)
    seam_polarity: int = 1
    # Exclude geoms whose name matches these patterns (e.g. visual tactile taxel spheres in mt_touch XMLs)
    ignore_geom_patterns: tuple[str, ...] = (r".*fingertip_\d+.*", r".*fingerpad_\d+.*")


@dataclass
class HandModelSpec:
    """Complete model, joint mapping, semantic contour rules, and safety limits for any N-DoF hand."""

    name: str
    side: str                                    # "right" | "left" | "neutral"
    model_path: Path                             # .xml (MJCF) or .urdf (URDF)
    base_frame: str
    palm_pivot_base_m: np.ndarray                # (3,) manipulation center in base_frame
    canonical_joint_names: tuple[str, ...]       # N canonical (policy/CAD) joints
    finger_groups: tuple[tuple[str, tuple[str, ...]], ...]  # ((group_name, (joint_names...)), ...)

    # Hardware <-> canonical mapping (optional; defaults to identity permutation +1 signs)
    hw_joint_names: tuple[str, ...] | None = None
    joint_signs: np.ndarray | None = None        # (N,) in {-1, +1}: q_raw_canon = signs * q_hw[hw_to_canon]
    cad_limits_deg: np.ndarray | None = None     # (N, 2) mechanical CAD hard stops
    hw_limits_deg: np.ndarray | None = None      # (N, 2) safe actuator limits
    open_pose_rad: np.ndarray | None = None      # (N,) safe neutral/open posture

    # Semantic contour & collision safety metadata
    semantic_rules: SemanticGeomRules = field(default_factory=SemanticGeomRules)
    tip_site_names: tuple[str, ...] = ()
    collision_base_socket_patterns: tuple[str, ...] = ("MPR", "CMP", "CMR", "thumb_MCP")
    thumb_palm_guard_type: str | None = None     # e.g. "revo3_right_sdf" | "revo3_left_sdf" | None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path).expanduser().resolve()
        self.palm_pivot_base_m = np.asarray(self.palm_pivot_base_m, dtype=np.float64).reshape(3)
        self.canonical_joint_names = tuple(self.canonical_joint_names)
        n = len(self.canonical_joint_names)
        if self.hw_joint_names is None:
            self.hw_joint_names = self.canonical_joint_names
        else:
            self.hw_joint_names = tuple(self.hw_joint_names)
        if self.joint_signs is None:
            self.joint_signs = np.ones(n, dtype=np.float64)
        else:
            self.joint_signs = np.asarray(self.joint_signs, dtype=np.float64).reshape(n)
            if not np.all(np.isin(self.joint_signs, [-1.0, 1.0])):
                raise ValueError("joint_signs must contain only -1 or +1")
        if self.cad_limits_deg is not None:
            self.cad_limits_deg = np.asarray(self.cad_limits_deg, dtype=np.float64).reshape(n, 2)
        if self.hw_limits_deg is not None:
            self.hw_limits_deg = np.asarray(self.hw_limits_deg, dtype=np.float64).reshape(n, 2)
        if self.open_pose_rad is not None:
            self.open_pose_rad = np.asarray(self.open_pose_rad, dtype=np.float64).reshape(n)

    @property
    def dof(self) -> int:
        return len(self.canonical_joint_names)

    @property
    def hw_to_canonical_indices(self) -> np.ndarray:
        assert self.hw_joint_names is not None
        return np.array([self.hw_joint_names.index(n) for n in self.canonical_joint_names], dtype=np.int64)

    @property
    def canonical_to_hw_indices(self) -> np.ndarray:
        assert self.hw_joint_names is not None
        return np.array([self.canonical_joint_names.index(n) for n in self.hw_joint_names], dtype=np.int64)

    @property
    def finger_group_names(self) -> tuple[str, ...]:
        return tuple(g[0] for g in self.finger_groups)

    def hw_to_canonical_raw(self, q_hw_rad: np.ndarray) -> np.ndarray:
        """Convert raw hardware encoder vector (hw order, rad) -> canonical raw vector (no dq_0)."""
        q = np.asarray(q_hw_rad, dtype=np.float64).reshape(self.dof)
        assert self.joint_signs is not None
        return self.joint_signs * q[self.hw_to_canonical_indices]

    def canonical_raw_to_hw(self, q_canon_raw_rad: np.ndarray) -> np.ndarray:
        """Convert canonical raw vector (no dq_0) -> hardware encoder vector (hw order, rad)."""
        q = np.asarray(q_canon_raw_rad, dtype=np.float64).reshape(self.dof)
        assert self.joint_signs is not None
        return (self.joint_signs * q)[self.canonical_to_hw_indices]

    def model_sha256(self) -> str:
        if not self.model_path.is_file():
            return ""
        return hashlib.sha256(self.model_path.read_bytes()).hexdigest()[:16]

    def build_mujoco_spec(
        self,
        *,
        offwidth: int | None = None,
        offheight: int | None = None,
        camera_name: str | None = None,
        camera_fovy_deg: float | None = None,
    ) -> mujoco.MjSpec:
        """Load MJCF or URDF into a self-contained MuJoCo MjSpec with optional offscreen camera."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Hand model file not found: {self.model_path}")

        spec = mujoco.MjSpec.from_file(str(self.model_path))
        if offwidth is not None:
            spec.visual.global_.offwidth = int(offwidth)
        if offheight is not None:
            spec.visual.global_.offheight = int(offheight)

        if camera_name is not None:
            cam_spec = spec.worldbody.add_camera(name=camera_name)
            cam_spec.pos = [0.35, 0.0, 0.25]
            cam_spec.quat = [1.0, 0.0, 0.0, 0.0]
            if camera_fovy_deg is not None:
                cam_spec.fovy = float(camera_fovy_deg)
        return spec

    def compile_mujoco(
        self,
        *,
        offwidth: int | None = None,
        offheight: int | None = None,
        camera_name: str | None = None,
        camera_fovy_deg: float | None = None,
    ) -> tuple[mujoco.MjModel, mujoco.MjData, np.ndarray, np.ndarray]:
        """Compile MuJoCo model and return (model, data, canonical_to_qpos_adr, canonical_to_dof_adr).

        Supports MJCF/URDF models whose internal joint order differs from canonical_joint_names.
        """
        spec = self.build_mujoco_spec(
            offwidth=offwidth,
            offheight=offheight,
            camera_name=camera_name,
            camera_fovy_deg=camera_fovy_deg,
        )
        m = spec.compile()
        d = mujoco.MjData(m)

        qpos_adrs = np.zeros(self.dof, dtype=np.int32)
        dof_adrs = np.zeros(self.dof, dtype=np.int32)
        for idx, jname in enumerate(self.canonical_joint_names):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                avail = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
                raise ValueError(
                    f"Canonical joint {jname!r} not found in {self.model_path.name}. Available: {avail}"
                )
            qpos_adrs[idx] = int(m.jnt_qposadr[jid])
            dof_adrs[idx] = int(m.jnt_dofadr[jid])
        return m, d, qpos_adrs, dof_adrs

    def classify_geoms(self, m: mujoco.MjModel) -> dict[str, Any]:
        """Classify every MuJoCo geom into semantic contour labels & finger groups.

        Labels:
          -1  : ignored / non-visual
           0  : excluded base / wrist clamp region
           1  : palm matte pad (e.g. dark silicone/rubber)
           2  : palm shell (e.g. white PC / aluminum)
          10+ : per-link finger matte pad or bright shell
        """
        rules = self.semantic_rules
        re_excl = [re.compile(p) for p in rules.excluded_body_patterns]
        re_palm = [re.compile(p) for p in rules.palm_body_patterns]
        re_palm_matte = [re.compile(p) for p in rules.palm_matte_body_patterns]
        re_fing_matte_b = [re.compile(p) for p in rules.finger_matte_body_patterns]
        re_fing_matte_g = [re.compile(p) for p in rules.finger_matte_geom_patterns]
        re_ignore_g = [re.compile(p) for p in rules.ignore_geom_patterns]

        def _match_any(text: str, pats: list[re.Pattern[str]]) -> bool:
            return any(p.search(text) is not None for p in pats)

        # Auto-detect whether the model uses geom group 2 or group 0 for visual meshes (URDF defaults to group 0!)
        has_configured_group = any(int(m.geom_group[i]) in rules.visual_geom_groups for i in range(m.ngeom))
        active_groups = set(rules.visual_geom_groups) if has_configured_group else {0, 1, 2}

        geom_label = np.full(m.ngeom, -1, dtype=np.int32)
        geom_is_palm = np.zeros(m.ngeom, dtype=bool)
        geom_finger_idx = np.full(m.ngeom, -1, dtype=np.int32)
        label_is_matte: dict[int, bool] = {}
        label_finger: dict[int, int] = {}

        # Build body->finger group lookup via kinematic tree ancestry from joints in finger_groups
        body_to_group: dict[int, int] = {}
        for g_idx, (g_name, j_names) in enumerate(self.finger_groups):
            seed_bodies: set[int] = set()
            for jn in j_names:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    seed_bodies.add(int(m.jnt_bodyid[jid]))
            # Mark seed bodies and all descendants
            for bid in range(1, m.nbody):
                cur = bid
                while cur > 0:
                    if cur in seed_bodies:
                        body_to_group[bid] = g_idx
                        break
                    cur = int(m.body_parentid[cur])

        label_id = 10
        label_map: dict[tuple[str, str], int] = {}

        for i in range(m.ngeom):
            if int(m.geom_group[i]) not in active_groups:
                continue
            b_id = int(m.geom_bodyid[i])
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
            if _match_any(gname, re_ignore_g) or _match_any(bname, re_ignore_g):
                continue

            if _match_any(bname, re_excl):
                geom_label[i] = 0
                continue

            if b_id not in body_to_group and _match_any(bname, re_palm):
                geom_is_palm[i] = True
                if _match_any(bname, re_palm_matte):
                    geom_label[i] = 1
                    label_is_matte[1] = True
                else:
                    geom_label[i] = 2
                    label_is_matte[2] = False
                continue

            f_idx = body_to_group.get(b_id, -1)
            if f_idx < 0:
                # Fallback name matching against finger group names
                for gi, (g_name, _) in enumerate(self.finger_groups):
                    if f"_{g_name.lower()}_" in bname.lower() or g_name.lower() in bname.lower():
                        f_idx = gi
                        break
            geom_finger_idx[i] = f_idx

            is_matte = _match_any(bname, re_fing_matte_b) or _match_any(gname, re_fing_matte_g)
            if is_matte:
                base = re.sub(r"_(rubber|touch)_link$", "", bname)
                key = (base, "matte")
            else:
                key = (bname, "shell")

            if key not in label_map:
                label_map[key] = label_id
                label_is_matte[label_id] = key[1] == "matte"
                label_finger[label_id] = f_idx
                label_id += 1
            geom_label[i] = label_map[key]

        return {
            "active_visual_groups": tuple(sorted(active_groups)),
            "geom_label": geom_label,
            "geom_is_palm": geom_is_palm,
            "geom_finger_idx": geom_finger_idx,
            "label_is_matte": label_is_matte,
            "label_finger": label_finger,
            "seam_polarity": int(rules.seam_polarity),
        }

    def get_effective_limits_rad(self) -> np.ndarray:
        """Return (N, 2) joint limits in radians (from hw_limits_deg or cad_limits_deg or MJCF)."""
        if self.hw_limits_deg is not None:
            return np.deg2rad(self.hw_limits_deg)
        if self.cad_limits_deg is not None:
            return np.deg2rad(self.cad_limits_deg)
        m, _, _, _ = self.compile_mujoco()
        out = np.zeros((self.dof, 2), dtype=np.float64)
        for i, jn in enumerate(self.canonical_joint_names):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            out[i] = m.jnt_range[jid]
        return out


def load_hand_spec(name_or_path: str | Path, *, model_override: str | Path | None = None) -> HandModelSpec:
    """Load a HandModelSpec from a built-in preset name (e.g. 'revo3_right') or YAML path."""
    p = Path(name_or_path)
    if not p.is_file():
        cand = BUILTIN_HANDS_DIR / f"{name_or_path}.yaml"
        if cand.is_file():
            p = cand
        else:
            raise FileNotFoundError(f"Hand spec preset or file not found: {name_or_path} (checked {cand})")

    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    model_path = Path(model_override) if model_override is not None else Path(data["model_path"])
    if not model_path.is_absolute():
        model_path = (p.parent / model_path).resolve()

    rules_raw = data.get("semantic_rules", {})
    rules = SemanticGeomRules(
        visual_geom_groups=tuple(int(v) for v in rules_raw.get("visual_geom_groups", [2])),
        excluded_body_patterns=tuple(rules_raw.get("excluded_body_patterns", [r".*_hand_base_link$"])),
        palm_body_patterns=tuple(rules_raw.get("palm_body_patterns", [r".*palm.*", r".*_hand_base_link$"])),
        palm_matte_body_patterns=tuple(rules_raw.get("palm_matte_body_patterns", [r".*palm_rubber.*", r".*palm_touch.*"])),
        finger_matte_body_patterns=tuple(rules_raw.get("finger_matte_body_patterns", [r".*rubber.*", r".*touch.*"])),
        finger_matte_geom_patterns=tuple(rules_raw.get("finger_matte_geom_patterns", [r".*DIP_link.*visual_0$"])),
        seam_polarity=int(rules_raw.get("seam_polarity", 1)),
        ignore_geom_patterns=tuple(rules_raw.get("ignore_geom_patterns", [r".*fingertip_\d+.*", r".*fingerpad_\d+.*"])),
    )

    finger_groups = tuple(
        (str(grp["name"]), tuple(str(j) for j in grp["joints"]))
        for grp in data["finger_groups"]
    )
    open_pose_rad = None
    if "open_pose_rad" in data:
        open_pose_rad = np.asarray(data["open_pose_rad"], dtype=np.float64)
    elif "open_pose_deg" in data:
        open_pose_rad = np.deg2rad(np.asarray(data["open_pose_deg"], dtype=np.float64))

    return HandModelSpec(
        name=str(data["name"]),
        side=str(data.get("side", "right")).lower(),
        model_path=model_path,
        base_frame=str(data["base_frame"]),
        palm_pivot_base_m=np.asarray(data["palm_pivot_base_m"], dtype=np.float64),
        canonical_joint_names=tuple(str(j) for j in data["canonical_joint_names"]),
        finger_groups=finger_groups,
        hw_joint_names=tuple(str(j) for j in data["hw_joint_names"]) if "hw_joint_names" in data else None,
        joint_signs=np.asarray(data["joint_signs"], dtype=np.float64) if "joint_signs" in data else None,
        cad_limits_deg=np.asarray(data["cad_limits_deg"], dtype=np.float64) if "cad_limits_deg" in data else None,
        hw_limits_deg=np.asarray(data["hw_limits_deg"], dtype=np.float64) if "hw_limits_deg" in data else None,
        open_pose_rad=open_pose_rad,
        semantic_rules=rules,
        tip_site_names=tuple(str(s) for s in data.get("tip_site_names", ())),
        collision_base_socket_patterns=tuple(
            str(s) for s in data.get("collision_base_socket_patterns", ("MPR", "CMP", "CMR", "thumb_MCP"))
        ),
        thumb_palm_guard_type=data.get("thumb_palm_guard_type"),
        extra_metadata=dict(data.get("metadata", {})),
    )
