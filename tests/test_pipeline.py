"""Unit and end-to-end integration tests for the declarative CalibrationPipeline."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from dex_hand_eye_calib.core.types import (
    CalibrationMode,
    CalibrationResult,
    ObservabilityReport,
    SE3Transform,
)
from dex_hand_eye_calib.pipeline import (
    CalibrationPipeline,
    QualityGateSpec,
    evaluate_quality_gates,
    list_plugins,
    register_exporter,
)


def _dummy_result(*, val_fing_med: float = 1.1, cond_ext: float = 40.0, under_obs: list[str] | None = None) -> CalibrationResult:
    T = SE3Transform(np.eye(3), np.array([0.2, 0.0, 0.1]))
    dq = np.zeros(21)
    obs = ObservabilityReport(
        palm_ext_condition_number=75.0,
        palm_ext_singular_values=[1e8] * 6,
        full_ext_condition_number=cond_ext,
        joint_schur_condition_number=900.0,
        joint_effective_info=[1e6] * 21,
        joint_ext_coupling_ratio=[0.2] * 21,
        dq_0_std_deg=[0.1] * 21,
        ext_std_pos_mm=[0.03, 0.03, 0.08],
        ext_std_rot_deg=[0.04, 0.04, 0.04],
        under_observed_joints=list(under_obs or []),
        sigma_px_mad=1.0,
        corr_inflation_factor=3.0,
    )
    return CalibrationResult(
        mode=CalibrationMode.JOINT_FULL,
        T_base_camera=T,
        T_camera_base=T.inverse(),
        dq_0_rad=dq,
        dq_0_deg=dq,
        dq_0_std_deg=dq,
        dscale=dq,
        joint_names=tuple(f"j{i}" for i in range(21)),
        delta_ext_pos_mm=1.0,
        delta_ext_rot_deg=0.2,
        train_before={"palm_med_px": 2.0, "fing_med_px": 3.0},
        train_after={
            "palm_med_px": 0.7,
            "fing_med_px": 0.95,
            "radial_distortion_bins": {
                "r_0.00_0.25": {"n": 500, "abs_med_px": 0.9, "signed_radial_bias_px": 0.08},
            },
        },
        val_before={"palm_med_px": 2.0, "fing_med_px": 3.0},
        val_after={"palm_med_px": 0.75, "fing_med_px": val_fing_med},
        observability=obs,
    )


def test_plugin_registry_and_quality_gates():
    plugins = list_plugins()
    assert "d405" in plugins["cameras"]
    assert "hikrobot" in plugins["cameras"]
    assert "revo3_sdk" in plugins["hand_drivers"]
    assert "reorientation_extrinsics_json" in plugins["exporters"]
    assert "pen_spin_joint_zeros_yaml" in plugins["exporters"]

    called: list[Path] = []

    @register_exporter("test_custom_exporter")
    def _custom_exp(result, hand_spec, target, opts):
        called.append(target)
        return None

    assert "test_custom_exporter" in list_plugins()["exporters"]

    gate = QualityGateSpec(
        max_train_palm_med_px=1.0,
        max_val_fing_med_px=1.5,
        max_cond_ext=100.0,
        max_radial_bias_px=0.3,
        max_under_observed_joints=0,
    )
    ev_pass = evaluate_quality_gates(_dummy_result(val_fing_med=1.1, cond_ext=40.0), gate)
    assert ev_pass.passed and not ev_pass.failures

    ev_fail = evaluate_quality_gates(
        _dummy_result(val_fing_med=2.4, cond_ext=180.0, under_obs=["j0"]), gate
    )
    assert not ev_fail.passed
    failed_metrics = {f.metric for f in ev_fail.failures}
    assert {"val_fing_med_px", "cond_ext", "under_observed_joints"} <= failed_metrics


def test_sim_end_to_end_multi_stage_pipeline(tmp_path: Path):
    pipe = CalibrationPipeline.from_yaml("sim_end_to_end_demo")
    assert pipe.validate() == []

    report = pipe.run(out_root=tmp_path / "sim_pipe_run", dry_run_export=True)
    assert report.passed
    assert report.summary_yaml.is_file()
    assert report.summary_json.is_file()

    assert report.stages["preflight_safety"].status == "passed"
    st_hr = report.stages["cam_highres_joint_zeros"]
    st_cu = report.stages["cam_closeup_extrinsics"]
    assert st_hr.status == "passed" and st_hr.result is not None
    assert st_cu.status == "passed" and st_cu.result is not None

    # Verify @stage:cam_highres_joint_zeros.dq_0 was passed verbatim into stage 3
    assert np.allclose(st_cu.result.dq_0_rad, st_hr.result.dq_0_rad, atol=1e-9)
    assert st_hr.extra["sim_gt_recovery"]["pos_err_mm"] < 2.5
    assert st_hr.extra["sim_gt_recovery"]["dq_mean_err_deg"] < 0.8
