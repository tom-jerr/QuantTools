from __future__ import annotations

import importlib.util
import statistics
from dataclasses import dataclass
from typing import Any, Literal

from quantools.diagnostics.sensitivity import DiagnosticReport
from quantools.schema.recipe import (
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    ResolvedModuleConfig,
    TransformConfig,
    resolve_unit_config,
)
from quantools.schema.types import UnitMetrics

AnomalyType = Literal[
    "high_mu_ratio",
    "high_weight_err",
    "high_e2e_sensitivity",
    "eval_drop_fallback",
]


@dataclass
class AnomalyDecision:
    unit_name: str
    reason: str
    anomaly_type: AnomalyType
    action_summary: str
    override: OverrideRule


@dataclass
class PolicyThresholds:
    mu_ratio_abs: float = 28.0
    mu_ratio_floor: float = 16.0
    weight_rel_l2_abs: float = 0.24
    weight_rel_l2_floor: float = 0.18
    output_sqnr_db_abs: float = 11.0
    output_sqnr_db_ceil: float = 14.0
    e2e_kl_abs: float = 0.05
    e2e_kl_floor: float = 0.02
    e2e_ppl_delta_abs: float = 0.5
    e2e_ppl_delta_floor: float = 0.1


def _mad_bounds(values: list[float], k: float) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values)
    sigma = 1.4826 * mad
    return med - k * sigma, med + k * sigma


def _is_active_quant_unit(m: UnitMetrics) -> bool:
    name = m.unit_name
    if "embed" in name or name.endswith(".norm") or name == "model.norm":
        return m.weight_rel_l2 > 0.0
    return True


def _has_package(pkg_name: str) -> bool:
    return importlib.util.find_spec(pkg_name) is not None


def _merge_override_rules(existing: OverrideRule, incoming: OverrideRule) -> OverrideRule:
    merged_scheme = existing.scheme
    if incoming.scheme is not None:
        if existing.scheme is None:
            merged_scheme = incoming.scheme
        else:
            s_data = existing.scheme.model_dump()
            patch = incoming.scheme.model_dump(exclude_unset=True)
            if "extra" in patch and isinstance(s_data.get("extra"), dict):
                merged_extra = dict(s_data["extra"])
                merged_extra.update(patch.pop("extra"))
                s_data["extra"] = merged_extra
            s_data.update(patch)
            merged_scheme = QuantScheme.model_validate(s_data)

    merged_transform = existing.transform
    if incoming.transform is not None:
        if existing.transform is None:
            merged_transform = incoming.transform
        else:
            t_data = existing.transform.model_dump()
            t_data.update(incoming.transform.model_dump(exclude_unset=True))
            merged_transform = TransformConfig.model_validate(t_data)

    merged_kv = existing.kv_cache
    if incoming.kv_cache is not None:
        if existing.kv_cache is None:
            merged_kv = incoming.kv_cache
        else:
            kv_data = existing.kv_cache.model_dump()
            kv_data.update(incoming.kv_cache.model_dump(exclude_unset=True))
            merged_kv = KVCacheConfig.model_validate(kv_data)

    return OverrideRule(
        pattern=existing.pattern,
        scheme=merged_scheme,
        transform=merged_transform,
        kv_cache=merged_kv,
        ignore_mode=incoming.ignore_mode if incoming.ignore_mode is not None else existing.ignore_mode,
        reason=incoming.reason if incoming.reason is not None else existing.reason,
    )


def _upsert_override(overrides: list[OverrideRule], new_rule: OverrideRule) -> list[OverrideRule]:
    out: list[OverrideRule] = []
    replaced = False
    for rule in overrides:
        if rule.pattern == new_rule.pattern and not replaced:
            out.append(_merge_override_rules(rule, new_rule))
            replaced = True
        elif rule.pattern != new_rule.pattern:
            out.append(rule)
    if not replaced:
        out.append(new_rule)
    return out


def _make_w8_scheme(base: QuantScheme, *, force_a8: bool = False) -> QuantScheme:
    a_bits = 8 if (force_a8 or base.a_bits is not None) else None
    a_type = "int" if a_bits is not None else None
    return QuantScheme(
        backend=base.backend,
        algorithm=base.algorithm,
        w_bits=8,
        w_type="int",
        w_float_dtype=None,
        w_symmetric=True,
        w_strategy="channel",
        group_size=None,
        a_bits=a_bits,
        a_type=a_type,
        a_symmetric=base.a_symmetric,
        a_dynamic=base.a_dynamic if a_bits is not None else True,
        a_strategy=base.a_strategy if a_bits is not None else "token",
    )


def _escalate_weight_err_scheme(curr: ResolvedModuleConfig) -> tuple[QuantScheme, str]:
    s = curr.scheme
    if s.algorithm in ("rtn", "gptq", "awq") and _has_package("auto_round"):
        gs = min(s.group_size or 128, 64)
        return (
            QuantScheme(
                backend="auto_round",
                algorithm="autoround",
                w_bits=s.w_bits,
                w_type=s.w_type,
                w_float_dtype=s.w_float_dtype,
                w_symmetric=s.w_symmetric,
                w_strategy="group",
                group_size=gs,
                a_bits=s.a_bits,
                a_type=s.a_type,
                a_symmetric=s.a_symmetric,
                a_dynamic=s.a_dynamic,
                a_strategy=s.a_strategy,
            ),
            f"AutoRound (W{s.w_bits}, g={gs})",
        )
    if s.algorithm == "rtn" and _has_package("llmcompressor"):
        gs = min(s.group_size or 128, 64)
        return (
            QuantScheme(
                backend="llm_compressor",
                algorithm="gptq",
                w_bits=s.w_bits,
                w_type=s.w_type,
                w_float_dtype=s.w_float_dtype,
                w_symmetric=s.w_symmetric,
                w_strategy="group",
                group_size=gs,
                a_bits=s.a_bits,
                a_type=s.a_type,
                a_symmetric=s.a_symmetric,
                a_dynamic=s.a_dynamic,
                a_strategy=s.a_strategy,
            ),
            f"GPTQ (W{s.w_bits}, g={gs})",
        )
    if s.w_bits < 8:
        return _make_w8_scheme(s), "W8 channel upgrade"
    return QuantScheme(ignore=True), f"Ignore ({curr.ignore_mode})"


def build_recipe_comments(decisions: list[AnomalyDecision]) -> dict[str, str]:
    """Build YAML comment annotations keyed by OverrideRule.pattern for save_recipe()."""
    return {
        d.override.pattern: f"[{d.anomaly_type}] {d.reason} -> {d.action_summary}"
        for d in decisions
    }


def generate_adaptive_recipe(
    base_recipe: Recipe,
    report: DiagnosticReport,
    mad_k: float = 3.0,
    thresholds: PolicyThresholds | None = None,
) -> tuple[Recipe, list[AnomalyDecision]]:
    """Generate a mixed-precision / rotation adaptive Recipe from forward sensitivity metrics."""
    t = thresholds or PolicyThresholds()
    active = [m for m in report.unit_metrics if _is_active_quant_unit(m)]
    if not active:
        return base_recipe.model_copy(deep=True), []

    mu_vals = [m.mu_ratio_max_mean for m in active]
    mu_med = statistics.median(mu_vals)
    _, mu_mad_hi = _mad_bounds(mu_vals, mad_k)
    _, rel_mad_hi = _mad_bounds([m.weight_rel_l2 for m in active], mad_k)
    sqnr_mad_lo, _ = _mad_bounds([m.output_sqnr_db for m in active], mad_k)
    kl_vals = [m.e2e_kl_div for m in active if m.e2e_kl_div is not None]
    ppl_vals = [m.e2e_ppl_delta for m in active if m.e2e_ppl_delta is not None]
    _, kl_mad_hi = _mad_bounds(kl_vals, mad_k)
    _, ppl_mad_hi = _mad_bounds(ppl_vals, mad_k)

    overrides = list(base_recipe.overrides)
    decisions: list[AnomalyDecision] = []

    for m in active:
        curr = resolve_unit_config(base_recipe, m.unit_name, m.unit_name)
        if curr.scheme.ignore:
            continue

        is_high_mu = (
            m.mu_ratio_max_mean >= t.mu_ratio_abs
            or (
                m.mu_ratio_max_mean >= t.mu_ratio_floor
                and m.mu_ratio_max_mean > max(mu_mad_hi, 1.5 * mu_med)
            )
        )
        is_high_w_err = (
            m.weight_rel_l2 >= t.weight_rel_l2_abs
            or (m.weight_rel_l2 >= t.weight_rel_l2_floor and m.weight_rel_l2 > rel_mad_hi)
            or m.output_sqnr_db <= t.output_sqnr_db_abs
            or (m.output_sqnr_db <= t.output_sqnr_db_ceil and m.output_sqnr_db < sqnr_mad_lo)
        )
        is_high_kl = m.e2e_kl_div is not None and (
            m.e2e_kl_div >= t.e2e_kl_abs
            or (m.e2e_kl_div >= t.e2e_kl_floor and m.e2e_kl_div > kl_mad_hi)
        )
        is_high_ppl = m.e2e_ppl_delta is not None and (
            m.e2e_ppl_delta >= t.e2e_ppl_delta_abs
            or (m.e2e_ppl_delta >= t.e2e_ppl_delta_floor and m.e2e_ppl_delta > ppl_mad_hi)
        )
        is_high_e2e = is_high_kl or is_high_ppl

        if is_high_mu:
            rot = TransformConfig(
                type="rotation",
                method="hadamard",
                scope="unit_local",
                mode="auto_fuse_or_online",
            )
            upgrade_prec = m.unit_name == "lm_head" or m.mu_ratio_max_mean >= 25.0 or is_high_e2e or is_high_w_err
            scheme = _make_w8_scheme(curr.scheme, force_a8=(m.unit_name == "lm_head")) if (upgrade_prec and curr.scheme.w_bits < 8) else None
            action_summary = "Hadamard rotation + W8A8" if scheme is not None else "Hadamard rotation"
            kl_part = f", KL={m.e2e_kl_div:.3f}" if m.e2e_kl_div is not None else ""
            reason = f"High mu_ratio={m.mu_ratio_max_mean:.1f}{kl_part}"
            rule = OverrideRule(
                pattern=m.unit_name,
                scheme=scheme,
                transform=rot,
                reason=f"{reason} -> {action_summary}",
            )
            overrides = _upsert_override(overrides, rule)
            decisions.append(
                AnomalyDecision(
                    unit_name=m.unit_name,
                    reason=reason,
                    anomaly_type="high_mu_ratio",
                    action_summary=action_summary,
                    override=rule,
                )
            )
        elif is_high_w_err:
            scheme, action_summary = _escalate_weight_err_scheme(curr)
            reason = f"weight_rel_l2={m.weight_rel_l2:.3f}, output_sqnr={m.output_sqnr_db:.1f}dB"
            rule = OverrideRule(
                pattern=m.unit_name,
                scheme=scheme,
                reason=f"{reason} -> {action_summary}",
            )
            overrides = _upsert_override(overrides, rule)
            decisions.append(
                AnomalyDecision(
                    unit_name=m.unit_name,
                    reason=reason,
                    anomaly_type="high_weight_err",
                    action_summary=action_summary,
                    override=rule,
                )
            )
        elif is_high_e2e:
            if curr.scheme.w_bits < 8:
                scheme = _make_w8_scheme(curr.scheme)
                action_summary = "W8 sensitivity upgrade"
            else:
                scheme = QuantScheme(ignore=True)
                action_summary = f"Preserve ({curr.ignore_mode})"
            kl_str = f"{m.e2e_kl_div:.3f}" if m.e2e_kl_div is not None else "n/a"
            ppl_str = f"{m.e2e_ppl_delta:+.3f}" if m.e2e_ppl_delta is not None else "n/a"
            reason = f"High E2E sensitivity (KL={kl_str}, dPPL={ppl_str})"
            rule = OverrideRule(
                pattern=m.unit_name,
                scheme=scheme,
                reason=f"{reason} -> {action_summary}",
            )
            overrides = _upsert_override(overrides, rule)
            decisions.append(
                AnomalyDecision(
                    unit_name=m.unit_name,
                    reason=reason,
                    anomaly_type="high_e2e_sensitivity",
                    action_summary=action_summary,
                    override=rule,
                )
            )

    updated = base_recipe.model_copy(deep=True)
    updated.overrides = overrides
    return updated, decisions


def _culprit_rank_score(m: UnitMetrics) -> float:
    return (
        (m.e2e_kl_div or 0.0) * 10.0
        + max(0.0, m.e2e_ppl_delta or 0.0)
        + m.weight_rel_l2 * 2.0
        + m.mu_ratio_max_mean / 20.0
        + max(0.0, 20.0 - m.output_sqnr_db) / 10.0
    )


def apply_eval_feedback(
    current_recipe: Recipe,
    report: DiagnosticReport,
    eval_results: dict[str, Any],
    round_idx: int = 0,
) -> tuple[Recipe, list[str], list[AnomalyDecision]]:
    """Gate downstream eval drops against EvalGateConfig and hot-swap Top-N culprit units."""
    baseline = eval_results.get("baseline") or {}
    quantized = eval_results.get("quantized") or {}
    gate = current_recipe.eval_gate
    max_drop = float(getattr(gate, "max_drop", 0.015))
    top_n = int(getattr(gate, "top_n_patch", getattr(gate, "fallback_top_k_layers", 4)))

    configured_metrics = list(getattr(gate, "metrics", []) or getattr(gate, "datasets", []) or [])
    common_keys = [k for k in baseline if k in quantized]
    if configured_metrics:
        keys_to_check = [k for k in configured_metrics if k in common_keys]
        if not keys_to_check:
            raise ValueError(
                f"None of eval_gate.metrics {configured_metrics!r} exist in both eval_results['baseline'] "
                f"({sorted(baseline.keys())}) and eval_results['quantized'] ({sorted(quantized.keys())})."
            )
    else:
        keys_to_check = common_keys

    failing: list[tuple[str, float]] = []
    for ds in keys_to_check:
        b_val = float(baseline[ds])
        q_val = float(quantized[ds])
        drop = b_val - q_val
        if drop > max_drop:
            failing.append((ds, drop))

    if not failing:
        return current_recipe.model_copy(deep=True), [], []

    fail_summary = ", ".join(f"{ds} drop={drop:.4f} > {max_drop:.4f}" for ds, drop in failing)

    candidates: list[tuple[float, UnitMetrics, ResolvedModuleConfig]] = []
    for m in report.unit_metrics:
        if not _is_active_quant_unit(m) and m.unit_name != "lm_head":
            continue
        curr = resolve_unit_config(current_recipe, m.unit_name, m.unit_name)
        if curr.scheme.ignore:
            continue
        candidates.append((_culprit_rank_score(m), m, curr))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[: max(0, top_n)]

    overrides = list(current_recipe.overrides)
    changed_units: list[str] = []
    decisions: list[AnomalyDecision] = []

    for _, m, curr in selected:
        rot: TransformConfig | None = curr.transform
        if curr.scheme.w_bits < 8:
            scheme = _make_w8_scheme(curr.scheme, force_a8=(m.unit_name == "lm_head"))
            added_rot = False
            if rot is None and m.mu_ratio_max_mean > 10.0:
                rot = TransformConfig(
                    type="rotation",
                    method="hadamard",
                    scope="unit_local",
                    mode="auto_fuse_or_online",
                )
                added_rot = True
            action_summary = "W8 + Hadamard fallback" if added_rot else "W8 fallback upgrade"
            ignore_mode = None
        else:
            scheme = QuantScheme(ignore=True)
            rot = None
            ignore_mode = current_recipe.ignore_mode
            action_summary = f"Ignore ({ignore_mode})"

        reason = f"Round {round_idx}: {fail_summary}"
        rule = OverrideRule(
            pattern=m.unit_name,
            scheme=scheme,
            transform=rot,
            ignore_mode=ignore_mode,
            reason=f"{reason} -> {action_summary}",
        )
        overrides = _upsert_override(overrides, rule)
        changed_units.append(m.unit_name)
        decisions.append(
            AnomalyDecision(
                unit_name=m.unit_name,
                reason=reason,
                anomaly_type="eval_drop_fallback",
                action_summary=action_summary,
                override=rule,
            )
        )

    updated = current_recipe.model_copy(deep=True)
    updated.overrides = overrides
    return updated, changed_units, decisions
