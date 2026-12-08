from __future__ import annotations

from quantools.diagnostics.metrics import (
    compute_kl_and_ppl,
    compute_mu_ratio,
    compute_output_error,
    compute_weight_error,
)
from quantools.diagnostics.policy import (
    AnomalyDecision,
    AnomalyType,
    PolicyThresholds,
    apply_eval_feedback,
    build_recipe_comments,
    generate_adaptive_recipe,
)
from quantools.diagnostics.sensitivity import DiagnosticReport, run_sensitivity_diagnosis


def __getattr__(name: str):
    if name == "render_diagnostic_charts":
        from quantools.diagnostics.visualizer import render_diagnostic_charts

        return render_diagnostic_charts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AnomalyDecision",
    "AnomalyType",
    "DiagnosticReport",
    "PolicyThresholds",
    "apply_eval_feedback",
    "build_recipe_comments",
    "compute_kl_and_ppl",
    "compute_mu_ratio",
    "compute_output_error",
    "compute_weight_error",
    "generate_adaptive_recipe",
    "render_diagnostic_charts",
    "run_sensitivity_diagnosis",
]
