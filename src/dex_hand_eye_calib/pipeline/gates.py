"""Declarative physical & numerical quality gates for automated calibration pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from dex_hand_eye_calib.core.types import CalibrationResult


@dataclass(frozen=True)
class QualityGateSpec:
    """Thresholds that a calibration stage must satisfy before exporting to production."""
    max_train_palm_med_px: float | None = None
    max_train_fing_med_px: float | None = None
    max_val_palm_med_px: float | None = None
    max_val_fing_med_px: float | None = None
    max_cond_palm: float | None = None
    max_cond_ext: float | None = None
    max_cond_q_schur: float | None = None
    max_radial_bias_px: float | None = None
    max_under_observed_joints: int | None = None
    max_repeatability_enc_deg: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "QualityGateSpec":
        if not data:
            return cls()
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown quality gate keys: {sorted(unknown)}")
        return cls(**{k: data[k] for k in data})


@dataclass
class GateCheckItem:
    metric: str
    actual: float | int
    limit: float | int
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "actual": round(float(self.actual), 4) if isinstance(self.actual, float) else int(self.actual),
            "limit": float(self.limit) if isinstance(self.limit, float) else int(self.limit),
            "passed": bool(self.passed),
        }


@dataclass
class GateEvaluation:
    passed: bool
    checks: list[GateCheckItem] = field(default_factory=list)

    @property
    def failures(self) -> list[GateCheckItem]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "num_checks": len(self.checks),
            "num_failures": len(self.failures),
            "checks": [c.to_dict() for c in self.checks],
        }


def _max_abs_radial_bias(metrics_block: dict[str, Any] | None) -> float | None:
    if not metrics_block:
        return None
    bins = metrics_block.get("radial_distortion_bins") or {}
    vals = [
        abs(float(b["signed_radial_bias_px"]))
        for b in bins.values()
        if isinstance(b, dict) and "signed_radial_bias_px" in b and int(b.get("n", 0)) >= 100
    ]
    return max(vals) if vals else None


def evaluate_quality_gates(result: CalibrationResult, spec: QualityGateSpec) -> GateEvaluation:
    """Evaluate all configured quality gates against a CalibrationResult."""
    checks: list[GateCheckItem] = []

    def _check_max(metric: str, actual: float | int | None, limit: float | int | None) -> None:
        if limit is None or actual is None:
            return
        checks.append(GateCheckItem(metric=metric, actual=actual, limit=limit, passed=bool(actual <= limit)))

    _check_max("train_palm_med_px", result.train_after.get("palm_med_px"), spec.max_train_palm_med_px)
    _check_max("train_fing_med_px", result.train_after.get("fing_med_px"), spec.max_train_fing_med_px)
    if result.val_after:
        _check_max("val_palm_med_px", result.val_after.get("palm_med_px"), spec.max_val_palm_med_px)
        _check_max("val_fing_med_px", result.val_after.get("fing_med_px"), spec.max_val_fing_med_px)

    obs = result.observability
    _check_max("cond_palm", obs.palm_ext_condition_number, spec.max_cond_palm)
    _check_max("cond_ext", obs.full_ext_condition_number, spec.max_cond_ext)
    if obs.joint_schur_condition_number > 0.0:
        _check_max("cond_q_schur", obs.joint_schur_condition_number, spec.max_cond_q_schur)
    _check_max("under_observed_joints", len(obs.under_observed_joints), spec.max_under_observed_joints)

    max_rad = _max_abs_radial_bias(result.train_after)
    _check_max("train_max_abs_radial_bias_px", max_rad, spec.max_radial_bias_px)

    rep = result.repeatability or {}
    if "encoder_diff_max_deg" in rep:
        _check_max("repeatability_enc_max_deg", float(rep["encoder_diff_max_deg"]), spec.max_repeatability_enc_deg)

    return GateEvaluation(passed=all(c.passed for c in checks), checks=checks)


def evaluate_cross_val_gates(eval_metrics: dict[str, Any], spec: QualityGateSpec) -> GateEvaluation:
    """Evaluate quality gates on a standalone cross-validation evaluation dict."""
    checks: list[GateCheckItem] = []

    def _check_max(metric: str, actual: float | None, limit: float | None) -> None:
        if limit is None or actual is None:
            return
        checks.append(GateCheckItem(metric=metric, actual=actual, limit=limit, passed=bool(actual <= limit)))

    _check_max("cross_val_palm_med_px", eval_metrics.get("palm_med_px"), spec.max_val_palm_med_px)
    _check_max("cross_val_fing_med_px", eval_metrics.get("fing_med_px"), spec.max_val_fing_med_px)
    _check_max("cross_val_max_abs_radial_bias_px", _max_abs_radial_bias(eval_metrics), spec.max_radial_bias_px)
    return GateEvaluation(passed=all(c.passed for c in checks), checks=checks)
