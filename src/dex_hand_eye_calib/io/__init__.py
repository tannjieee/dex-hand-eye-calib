"""Dataset persistence, legacy config loaders, MJCF zero baking, overlay rendering, and reports."""
from dex_hand_eye_calib.io.dataset import (
    load_dataset,
    load_extrinsics_any,
    load_joint_zeros_any,
    save_dataset,
)
from dex_hand_eye_calib.io.mjcf_exporter import (
    bake_joint_zeros_into_mjcf,
    verify_baked_mjcf_equivalence,
)
from dex_hand_eye_calib.io.report import (
    format_summary_table,
    generate_before_after_grids,
    render_overlay_bgr,
    save_calibration_report,
)

__all__ = [
    "bake_joint_zeros_into_mjcf",
    "format_summary_table",
    "generate_before_after_grids",
    "load_dataset",
    "load_extrinsics_any",
    "load_joint_zeros_any",
    "render_overlay_bgr",
    "save_calibration_report",
    "save_dataset",
    "verify_baked_mjcf_equivalence",
]
