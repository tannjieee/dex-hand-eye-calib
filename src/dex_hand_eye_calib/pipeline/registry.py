"""Extensible plugin registries for cameras, hand drivers, and calibration exporters.

New hardware or output formats can be plugged in without modifying core solver or pipeline code:
  - Decorate a factory with `@register_camera("my_cam")`, `@register_hand_driver("my_hand")`,
    or `@register_exporter("my_format")`.
  - Or reference any external callable directly in YAML via `"pkg.module:callable_name"`.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable

from dex_hand_eye_calib.core.types import CalibrationResult
from dex_hand_eye_calib.drivers.camera_base import CameraSource
from dex_hand_eye_calib.drivers.hand_base import HandRobotDriver
from dex_hand_eye_calib.models.hand_spec import BUILTIN_CAMERAS_DIR, HandModelSpec

CameraFactory = Callable[..., CameraSource]
HandDriverFactory = Callable[..., HandRobotDriver | None]
ExporterFn = Callable[[CalibrationResult, HandModelSpec, Path, dict[str, Any]], Path | None]

_CAMERA_REGISTRY: dict[str, CameraFactory] = {}
_HAND_DRIVER_REGISTRY: dict[str, HandDriverFactory] = {}
_EXPORTER_REGISTRY: dict[str, ExporterFn] = {}
_BUILTINS_LOADED = False


def _resolve_dotted_callable(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"Plugin callable spec must use 'module.path:func_name' format, got: {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    if not callable(fn):
        raise TypeError(f"Resolved plugin object {spec!r} is not callable.")
    return fn


def register_camera(name: str, *aliases: str) -> Callable[[CameraFactory], CameraFactory]:
    """Register a camera factory under `name` and optional aliases."""
    def _wrap(fn: CameraFactory) -> CameraFactory:
        for key in (name, *aliases):
            _CAMERA_REGISTRY[key.lower()] = fn
        return fn
    return _wrap


def register_hand_driver(name: str, *aliases: str) -> Callable[[HandDriverFactory], HandDriverFactory]:
    """Register a dexterous hand driver factory under `name` and optional aliases."""
    def _wrap(fn: HandDriverFactory) -> HandDriverFactory:
        for key in (name, *aliases):
            _HAND_DRIVER_REGISTRY[key.lower()] = fn
        return fn
    return _wrap


def register_exporter(name: str, *aliases: str) -> Callable[[ExporterFn], ExporterFn]:
    """Register an atomic calibration exporter under `name` and optional aliases."""
    def _wrap(fn: ExporterFn) -> ExporterFn:
        for key in (name, *aliases):
            _EXPORTER_REGISTRY[key.lower()] = fn
        return fn
    return _wrap


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True

    @register_camera("realsense", "d405", "d435i")
    def _make_realsense(
        *,
        camera_type: str = "d405",
        camera_config: Path | None = None,
        serial: str | None = None,
        **kwargs: Any,
    ) -> CameraSource:
        from dex_hand_eye_calib.drivers.camera_realsense import RealSenseCamera

        if camera_config is not None:
            return RealSenseCamera.from_yaml(camera_config)
        ct = camera_type.lower()
        default_cfg = BUILTIN_CAMERAS_DIR / "d405_default.yaml"
        if ct == "d405" and default_cfg.is_file() and not serial and not kwargs:
            return RealSenseCamera.from_yaml(default_cfg)
        model = "D435I" if ct == "d435i" else ("D405" if ct == "d405" else "")
        return RealSenseCamera(model_filter=model, serial=serial, **kwargs)

    @register_camera("hikrobot", "mvs")
    def _make_hikrobot(
        *,
        camera_type: str = "hikrobot",
        camera_config: Path | None = None,
        **kwargs: Any,
    ) -> CameraSource:
        from dex_hand_eye_calib.drivers.camera_hikrobot import HikrobotMvsCamera

        cfg_path = camera_config or (BUILTIN_CAMERAS_DIR / "hikrobot_cs016.yaml")
        return HikrobotMvsCamera.from_yaml(cfg_path)

    @register_camera("offline")
    def _make_offline(*, dataset_dir: Path | str, **kwargs: Any) -> CameraSource:
        from dex_hand_eye_calib.drivers.camera_offline import OfflineDatasetCamera

        return OfflineDatasetCamera(dataset_dir, **kwargs)

    @register_hand_driver("revo3", "revo3_sdk")
    def _make_revo3(
        hand_spec: HandModelSpec,
        *,
        port: str | None = None,
        serial: str | None = None,
        **kwargs: Any,
    ) -> HandRobotDriver:
        from dex_hand_eye_calib.drivers.hand_revo3 import Revo3SdkDriver

        return Revo3SdkDriver(hand_spec, port=port, serial=serial, **kwargs)

    @register_hand_driver("none", "passive_none")
    def _make_none(hand_spec: HandModelSpec, **kwargs: Any) -> HandRobotDriver | None:
        return None

    @register_exporter("reorientation_extrinsics_json", "d405_extrinsics_json")
    def _export_reorientation_ext(
        result: CalibrationResult,
        hand_spec: HandModelSpec,
        target_path: Path,
        options: dict[str, Any],
    ) -> Path | None:
        from dex_hand_eye_calib.io.legacy_exporters import export_to_reorientation_extrinsics_json

        method_tag = str(options.get("method_tag", "dex_hand_eye_calib_pipeline"))
        return export_to_reorientation_extrinsics_json(result, target_path, method_tag=method_tag)

    @register_exporter("pen_spin_joint_zeros_yaml", "revo3_joint_zeros_yaml")
    def _export_pen_spin_zeros(
        result: CalibrationResult,
        hand_spec: HandModelSpec,
        target_path: Path,
        options: dict[str, Any],
    ) -> Path | None:
        from dex_hand_eye_calib.io.legacy_exporters import export_to_pen_spin_joint_zeros_yaml

        return export_to_pen_spin_joint_zeros_yaml(result, hand_spec, target_path)

    @register_exporter("standard_report")
    def _export_standard_report(
        result: CalibrationResult,
        hand_spec: HandModelSpec,
        target_path: Path,
        options: dict[str, Any],
    ) -> Path | None:
        from dex_hand_eye_calib.io.report import save_calibration_report

        save_calibration_report(target_path, result, hand_spec)
        return None

    @register_exporter("calibrated_mjcf_xml", "bake_mjcf")
    def _export_calibrated_mjcf(
        result: CalibrationResult,
        hand_spec: HandModelSpec,
        target_path: Path,
        options: dict[str, Any],
    ) -> Path | None:
        from dex_hand_eye_calib.io.mjcf_exporter import bake_joint_zeros_into_mjcf

        src_xml = Path(options["source_xml"]) if "source_xml" in options else hand_spec.model_path
        standalone = bool(options.get("standalone", False))
        bake_joint_zeros_into_mjcf(
            src_xml,
            result.joint_names,
            result.dq_0_rad,
            target_path,
            standalone=standalone,
            verify_equivalence=bool(options.get("verify_equivalence", True)),
        )
        return None


def create_camera(
    camera_type: str,
    *,
    camera_config: Path | None = None,
    **kwargs: Any,
) -> CameraSource:
    _ensure_builtins()
    if ":" in camera_type:
        fn = _resolve_dotted_callable(camera_type)
        return fn(camera_config=camera_config, **kwargs)
    key = camera_type.lower()
    if key not in _CAMERA_REGISTRY:
        raise ValueError(
            f"Unknown camera plugin {camera_type!r}. Available: {sorted(_CAMERA_REGISTRY.keys())}"
        )
    return _CAMERA_REGISTRY[key](camera_type=camera_type, camera_config=camera_config, **kwargs)


def create_hand_driver(
    driver_type: str,
    hand_spec: HandModelSpec,
    **kwargs: Any,
) -> HandRobotDriver | None:
    _ensure_builtins()
    if ":" in driver_type:
        fn = _resolve_dotted_callable(driver_type)
        return fn(hand_spec, **kwargs)
    key = driver_type.lower()
    if key not in _HAND_DRIVER_REGISTRY:
        raise ValueError(
            f"Unknown hand driver plugin {driver_type!r}. Available: {sorted(_HAND_DRIVER_REGISTRY.keys())}"
        )
    return _HAND_DRIVER_REGISTRY[key](hand_spec, **kwargs)


def run_exporter(
    exporter_type: str,
    result: CalibrationResult,
    hand_spec: HandModelSpec,
    target_path: Path,
    options: dict[str, Any] | None = None,
) -> Path | None:
    _ensure_builtins()
    opts = dict(options or {})
    if ":" in exporter_type:
        fn = _resolve_dotted_callable(exporter_type)
        return fn(result, hand_spec, target_path, opts)
    key = exporter_type.lower()
    if key not in _EXPORTER_REGISTRY:
        raise ValueError(
            f"Unknown exporter plugin {exporter_type!r}. Available: {sorted(_EXPORTER_REGISTRY.keys())}"
        )
    return _EXPORTER_REGISTRY[key](result, hand_spec, target_path, opts)


def list_plugins() -> dict[str, list[str]]:
    _ensure_builtins()
    return {
        "cameras": sorted(_CAMERA_REGISTRY.keys()),
        "hand_drivers": sorted(_HAND_DRIVER_REGISTRY.keys()),
        "exporters": sorted(_EXPORTER_REGISTRY.keys()),
    }
