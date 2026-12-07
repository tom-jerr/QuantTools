from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantools.diagnostics import (
    AnomalyDecision,
    DiagnosticReport,
    apply_eval_feedback,
    build_recipe_comments,
    compute_kl_and_ppl,
    compute_mu_ratio,
    compute_output_error,
    compute_weight_error,
    generate_adaptive_recipe,
    render_diagnostic_charts,
    run_sensitivity_diagnosis,
)
from quantools.distributed import ActivationCache, LayerStreamingEngine
from quantools.io.decoder import DecoderRegistry
from quantools.io.loader import LazyShardLoader, StorageTransport
from quantools.diagnostics.sensitivity import _fake_quant_kv_tensor
from quantools.schema.recipe import (
    EvalGateConfig,
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    TransformConfig,
    load_recipe,
    resolve_unit_config,
    save_recipe,
)
from quantools.schema.types import DistContext, UnitMetrics
from quantools.telemetry import StageProfiler
from quantools.topology.adapter import parse_topology


def _clone_and_perturb_tiny_moe(src_dir: Path, dst_dir: Path) -> Path:
    """Copy a sharded TinyMoE checkpoint and inject an outlier lm_head + noisy layer 2."""
    shutil.copytree(src_dir, dst_dir)
    index_path = dst_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key == "lm_head.weight" or key.startswith("model.layers.2."):
            by_shard.setdefault(shard, []).append(key)

    gen = torch.Generator().manual_seed(1234)
    for shard_name, keys_to_edit in by_shard.items():
        shard_path = dst_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        for k in keys_to_edit:
            if k == "lm_head.weight":
                w = tensors[k].to(torch.float32).clone()
                # Inject a strong 50x outlier channel on column 0.
                w[:, 0] = w[:, 0] * 50.0 + 2.5
                tensors[k] = w.to(torch.bfloat16)
            elif k.startswith("model.layers.2.") and k.endswith(".weight") and tensors[k].ndim == 2:
                if ".mlp.gate." in k:
                    continue
                # Create high within-group variance while keeping mu_ratio moderate (< 12):
                # ~8% sparse 10x spikes inflate quantization scale across normal weights -> high weight_rel_l2.
                w = tensors[k].to(torch.float32).clone()
                rows, cols = w.shape
                spikes = (torch.rand((rows, cols), generator=gen) < 0.04).to(torch.float32)
                signs = torch.where(torch.rand((rows, cols), generator=gen) < 0.5, -1.0, 1.0)
                w = w + spikes * signs * 0.45
                tensors[k] = w.to(torch.bfloat16)

        save_file(tensors, shard_path)
    return dst_dir


def test_metrics_epsilon_safe_on_zero_tensor_and_exact_kl() -> None:
    # Review Focus #5: zero & empty tensors produce finite metrics (no NaN/Inf).
    zero_act = torch.zeros(2, 8, 32, dtype=torch.bfloat16)
    mu_zero = compute_mu_ratio(zero_act)
    assert set(mu_zero.keys()) == {"mu_ratio_max_mean", "mu_ratio_p999_mean", "kurtosis"}
    assert all(math.isfinite(v) for v in mu_zero.values())
    assert mu_zero["mu_ratio_max_mean"] == 0.0
    assert mu_zero["mu_ratio_p999_mean"] == 0.0
    assert mu_zero["kurtosis"] == 0.0

    mu_empty = compute_mu_ratio(torch.zeros(0, 16))
    assert all(math.isfinite(v) for v in mu_empty.values())

    # Strong 50x outlier channel elevates mu_ratio and kurtosis.
    outlier_act = torch.randn(4, 16, 64, dtype=torch.float32) * 0.05
    outlier_act[..., 0] = 2.5
    mu_out = compute_mu_ratio(outlier_act)
    assert mu_out["mu_ratio_max_mean"] > 20.0
    assert mu_out["kurtosis"] > 10.0

    w_err_zero = compute_weight_error(torch.zeros(16, 16), torch.zeros(16, 16))
    assert set(w_err_zero.keys()) == {"rel_l2", "sqnr_db"}
    assert all(math.isfinite(v) for v in w_err_zero.values())
    assert w_err_zero["rel_l2"] == 0.0
    assert w_err_zero["sqnr_db"] > 50.0

    w_err_nz = compute_weight_error(torch.zeros(16, 16), torch.ones(16, 16) * 0.1)
    assert all(math.isfinite(v) for v in w_err_nz.values())
    assert w_err_nz["rel_l2"] > 0.0

    y_err_zero = compute_output_error(torch.zeros(2, 4, 16), torch.zeros(2, 4, 16))
    assert set(y_err_zero.keys()) == {"mse", "cosine", "sqnr_db"}
    assert all(math.isfinite(v) for v in y_err_zero.values())
    assert y_err_zero["mse"] == 0.0
    assert y_err_zero["cosine"] == pytest.approx(1.0)

    # Identical logits -> kl_div == 0.0, ppl_delta == 0.0; perturbed logits -> kl_div > 0.0.
    logits_fp = torch.randn(2, 6, 32, dtype=torch.float32)
    target_ids = torch.randint(0, 32, (2, 6), dtype=torch.long)

    kl_same = compute_kl_and_ppl(logits_fp, logits_fp.clone(), target_ids)
    assert set(kl_same.keys()) == {"kl_div", "ppl_fp", "ppl_q", "ppl_delta"}
    assert kl_same["kl_div"] == pytest.approx(0.0, abs=1e-7)
    assert kl_same["ppl_delta"] == pytest.approx(0.0, abs=1e-6)

    logits_perturbed = logits_fp + torch.randn_like(logits_fp) * 0.75
    kl_diff = compute_kl_and_ppl(logits_fp, logits_perturbed, target_ids)
    assert all(math.isfinite(v) for v in kl_diff.values())
    assert kl_diff["kl_div"] > 0.05
    assert kl_diff["ppl_fp"] > 1.0 and kl_diff["ppl_q"] > 1.0

    kl_zeros = compute_kl_and_ppl(torch.zeros(2, 4, 16), torch.zeros(2, 4, 16), torch.zeros(2, 4, dtype=torch.long))
    assert all(math.isfinite(v) for v in kl_zeros.values())
    assert kl_zeros["kl_div"] == 0.0


def test_sensitivity_and_policy_detects_outlier_lm_head_and_noisy_layer(
    tiny_moe_bf16_dir: Path, tmp_path: Path
) -> None:
    model_dir = _clone_and_perturb_tiny_moe(tiny_moe_bf16_dir, tmp_path / "perturbed_moe")
    topo = parse_topology(model_dir)
    loader = LazyShardLoader(model_dir, topo, DecoderRegistry())
    dist_ctx = DistContext()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
        cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
        profiler=StageProfiler(),
        dist_ctx=dist_ctx,
    )

    base_recipe = Recipe(
        model_path=str(model_dir),
        output_dir=str(tmp_path / "out"),
        defaults=QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=4,
            w_type="int",
            w_symmetric=True,
            w_strategy="group",
            group_size=128,
            a_bits=8,
            a_type="int",
            a_dynamic=True,
            a_strategy="token",
        ),
        kv_cache=KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="head"),
    )
    calib_tokens = torch.tensor([[1, 5, 13, 27, 42, 64], [3, 19, 31, 55, 88, 120]], dtype=torch.long)

    report = run_sensitivity_diagnosis(engine, loader, base_recipe, calib_tokens, top_k_e2e=3)
    assert isinstance(report, DiagnosticReport)
    assert len(report.unit_metrics) >= 6
    assert "lm_head" in report.topk_e2e
    assert "model.layers.0" in report.topk_e2e
    assert "model.layers.3" in report.topk_e2e
    assert len(report.topk_e2e) <= 3
    assert "kv_cache" in report.component_matrix
    assert "routed_experts_p95" in report.component_matrix
    assert "lm_head" in report.component_matrix

    by_name = {m.unit_name: m for m in report.unit_metrics}
    assert by_name["lm_head"].mu_ratio_max_mean > 20.0
    assert by_name["lm_head"].e2e_kl_div is not None and by_name["lm_head"].e2e_kl_div >= 0.0
    assert by_name["model.layers.2"].weight_rel_l2 > by_name["model.layers.1"].weight_rel_l2

    adaptive_recipe, decisions = generate_adaptive_recipe(base_recipe, report, mad_k=2.5)
    decisions_by_unit = {d.unit_name: d for d in decisions}

    assert "lm_head" in decisions_by_unit
    lm_dec = decisions_by_unit["lm_head"]
    assert lm_dec.anomaly_type == "high_mu_ratio"
    assert lm_dec.override.transform is not None
    assert lm_dec.override.transform.type == "rotation"
    assert lm_dec.override.transform.scope == "unit_local"

    assert "model.layers.2" in decisions_by_unit
    l2_dec = decisions_by_unit["model.layers.2"]
    assert l2_dec.anomaly_type in ("high_weight_err", "high_e2e_sensitivity")
    l2_cfg = resolve_unit_config(adaptive_recipe, "model.layers.2", "model.layers.2.self_attn.q_proj")
    assert (
        l2_cfg.scheme.w_bits > base_recipe.defaults.w_bits
        or l2_cfg.scheme.algorithm != base_recipe.defaults.algorithm
        or (l2_cfg.scheme.group_size or 128) < (base_recipe.defaults.group_size or 128)
    )

    recipe_path = tmp_path / "recipe.yaml"
    comments = build_recipe_comments(decisions)
    save_recipe(adaptive_recipe, recipe_path, comments=comments)
    yaml_text = recipe_path.read_text(encoding="utf-8")
    assert "#" in yaml_text
    assert lm_dec.reason in yaml_text or lm_dec.action_summary in yaml_text
    reloaded = load_recipe(recipe_path)
    assert len(reloaded.overrides) == len(adaptive_recipe.overrides)

    # Re-diagnosing with adaptive_recipe must improve lm_head mu_ratio & E2E KL and layer 2 SQNR.
    after_report = run_sensitivity_diagnosis(engine, loader, adaptive_recipe, calib_tokens, top_k_e2e=3)
    after_by_name = {m.unit_name: m for m in after_report.unit_metrics}
    assert after_by_name["lm_head"].mu_ratio_max_mean < by_name["lm_head"].mu_ratio_max_mean
    assert (after_by_name["lm_head"].e2e_kl_div or 0.0) < (by_name["lm_head"].e2e_kl_div or 1.0)
    assert after_by_name["model.layers.2"].output_sqnr_db > by_name["model.layers.2"].output_sqnr_db

    # DiagnosticReport JSON persistence roundtrip & StageProfiler timings populated.
    metrics_json = tmp_path / "metrics.json"
    report.save_json(metrics_json)
    loaded_report = DiagnosticReport.load_json(metrics_json)
    assert [m.unit_name for m in loaded_report.unit_metrics] == [m.unit_name for m in report.unit_metrics]
    assert engine.profiler.summary()["lm_head"]["compute"] > 0.0


def test_external_eval_feedback_triggers_targeted_hotswap_only_on_drop() -> None:
    base_recipe = Recipe(
        model_path="/models/tiny-moe",
        output_dir="/runs/out",
        defaults=QuantScheme(backend="native_rtn", algorithm="rtn", w_bits=4, group_size=128),
        eval_gate=EvalGateConfig(max_drop=0.015, metrics=["gsm8k"], top_n_patch=2),
    )
    unit_metrics = [
        UnitMetrics("model.layers.0", 5.0, 4.1, 3.0, 0.14, 17.0, 0.002, 0.996, 22.0, e2e_kl_div=0.02, e2e_ppl_delta=0.1),
        UnitMetrics("model.layers.1", 4.8, 3.9, 3.0, 0.12, 18.5, 0.001, 0.998, 25.0, e2e_kl_div=0.005, e2e_ppl_delta=0.02),
        UnitMetrics("model.layers.2", 8.2, 5.5, 4.5, 0.38, 8.4, 0.045, 0.940, 11.0, e2e_kl_div=0.12, e2e_ppl_delta=1.4),
        UnitMetrics("model.layers.3", 5.2, 4.0, 3.1, 0.15, 16.5, 0.003, 0.995, 20.5, e2e_kl_div=0.01, e2e_ppl_delta=0.05),
        UnitMetrics("lm_head", 44.0, 18.0, 35.0, 0.31, 10.2, 0.080, 0.910, 9.5, e2e_kl_div=0.19, e2e_ppl_delta=2.1),
    ]
    report = DiagnosticReport(unit_metrics=unit_metrics, component_matrix={}, topk_e2e={})

    # 1. Passing eval within max_drop -> no changes.
    passing_eval = {"baseline": {"gsm8k": 0.89}, "quantized": {"gsm8k": 0.88}}
    unchanged_recipe, changed_ok, dec_ok = apply_eval_feedback(base_recipe, report, passing_eval, round_idx=0)
    assert changed_ok == []
    assert dec_ok == []
    assert unchanged_recipe.overrides == base_recipe.overrides

    # 2. Failing eval (0.89 - 0.86 = 0.03 > 0.015) -> patches Top-2 culprit units (`lm_head`, `model.layers.2`).
    failing_eval = {"baseline": {"gsm8k": 0.89}, "quantized": {"gsm8k": 0.86}}
    patched_recipe, changed_fail, dec_fail = apply_eval_feedback(base_recipe, report, failing_eval, round_idx=0)
    assert len(changed_fail) == 2
    assert set(changed_fail) == {"lm_head", "model.layers.2"}
    assert all(isinstance(d, AnomalyDecision) and d.anomaly_type == "eval_drop_fallback" for d in dec_fail)

    lm_cfg = resolve_unit_config(patched_recipe, "lm_head", "lm_head")
    l2_cfg = resolve_unit_config(patched_recipe, "model.layers.2", "model.layers.2")
    l1_cfg = resolve_unit_config(patched_recipe, "model.layers.1", "model.layers.1")
    assert lm_cfg.scheme.w_bits >= 8
    assert l2_cfg.scheme.w_bits >= 8
    assert l1_cfg.scheme.w_bits == 4  # Untouched layers stay at base scheme

    # 3. Second feedback round escalates patched units further to ignore/preserve.
    r2_recipe, changed_r2, _ = apply_eval_feedback(patched_recipe, report, failing_eval, round_idx=1)
    assert len(changed_r2) >= 1
    assert resolve_unit_config(r2_recipe, "lm_head", "lm_head").scheme.ignore is True


def test_visualizer_outputs_4_png_charts_and_interactive_html_with_annotations(tmp_path: Path) -> None:
    unit_names = ["model.embed_tokens", "model.layers.0", "model.layers.1", "model.layers.2", "model.layers.3", "lm_head"]
    before_metrics = [
        UnitMetrics("model.embed_tokens", 4.1, 3.4, 3.0, 0.00, 100.0, 0.000, 1.000, 100.0, e2e_kl_div=0.001, e2e_ppl_delta=0.01),
        UnitMetrics("model.layers.0", 6.2, 4.5, 3.4, 0.16, 16.0, 0.004, 0.994, 21.0, e2e_kl_div=0.030, e2e_ppl_delta=0.25),
        UnitMetrics("model.layers.1", 5.5, 4.1, 3.1, 0.14, 17.2, 0.002, 0.997, 24.0, e2e_kl_div=0.008, e2e_ppl_delta=0.05),
        UnitMetrics("model.layers.2", 9.8, 6.2, 5.1, 0.42, 7.8, 0.055, 0.925, 10.5, e2e_kl_div=0.110, e2e_ppl_delta=1.35),
        UnitMetrics("model.layers.3", 6.0, 4.3, 3.3, 0.15, 16.5, 0.003, 0.995, 22.0, e2e_kl_div=0.025, e2e_ppl_delta=0.18),
        UnitMetrics("lm_head", 42.8, 19.5, 38.0, 0.34, 9.4, 0.095, 0.895, 9.0, e2e_kl_div=0.190, e2e_ppl_delta=2.40),
    ]
    after_metrics = [
        UnitMetrics("model.embed_tokens", 4.1, 3.4, 3.0, 0.00, 100.0, 0.000, 1.000, 100.0, e2e_kl_div=0.001, e2e_ppl_delta=0.01),
        UnitMetrics("model.layers.0", 6.2, 4.5, 3.4, 0.16, 16.0, 0.004, 0.994, 21.0, e2e_kl_div=0.030, e2e_ppl_delta=0.25),
        UnitMetrics("model.layers.1", 5.5, 4.1, 3.1, 0.14, 17.2, 0.002, 0.997, 24.0, e2e_kl_div=0.008, e2e_ppl_delta=0.05),
        UnitMetrics("model.layers.2", 6.4, 4.6, 3.2, 0.02, 34.0, 0.001, 0.999, 32.0, e2e_kl_div=0.006, e2e_ppl_delta=0.04),
        UnitMetrics("model.layers.3", 6.0, 4.3, 3.3, 0.15, 16.5, 0.003, 0.995, 22.0, e2e_kl_div=0.025, e2e_ppl_delta=0.18),
        UnitMetrics("lm_head", 5.8, 4.2, 3.1, 0.01, 38.0, 0.001, 0.999, 35.0, e2e_kl_div=0.004, e2e_ppl_delta=0.03),
    ]
    component_matrix = {
        "q_proj": {u: 0.14 for u in unit_names[1:5]},
        "k_proj": {u: 0.13 for u in unit_names[1:5]},
        "v_proj": {u: 0.13 for u in unit_names[1:5]},
        "o_proj": {u: 0.15 for u in unit_names[1:5]},
        "kv_cache": {u: 0.04 for u in unit_names[1:5]},
        "moe_router": {u: 0.05 for u in unit_names[1:5]},
        "shared_expert": {u: 0.16 for u in unit_names[1:5]},
        "routed_experts_p95": {"model.layers.0": 0.16, "model.layers.1": 0.15, "model.layers.2": 0.44, "model.layers.3": 0.16},
        "lm_head": {"lm_head": 0.34},
    }
    report = DiagnosticReport(unit_metrics=before_metrics, component_matrix=component_matrix, topk_e2e={})
    after_report = DiagnosticReport(unit_metrics=after_metrics, component_matrix=component_matrix, topk_e2e={})

    base_recipe = Recipe(model_path="/models/tiny", output_dir=str(tmp_path), defaults=QuantScheme(w_bits=4))
    _, decisions = generate_adaptive_recipe(base_recipe, report)
    assert len(decisions) >= 2

    profiler_summary = {
        u: {"io_decode": 0.02 + 0.005 * i, "comm": 0.01, "compute": 0.05 + 0.01 * i, "export": 0.01}
        for i, u in enumerate(unit_names)
    }
    eval_comparison = {
        "baseline": {"gsm8k": 0.89, "mmlu": 0.78},
        "quantized": {"gsm8k": 0.855, "mmlu": 0.76},
        "patched": {"gsm8k": 0.886, "mmlu": 0.778},
    }

    out_dir = tmp_path / "charts"
    artifacts = render_diagnostic_charts(
        report=report,
        decisions=decisions,
        out_dir=out_dir,
        profiler_summary=profiler_summary,
        before_after_report=after_report,
        eval_comparison=eval_comparison,
    )

    expected_pngs = [
        "chart1_layer_sensitivity.png",
        "chart2_component_heatmap.png",
        "chart3_accuracy_before_after.png",
        "chart4_perf_bottleneck.png",
    ]
    for fname in expected_pngs:
        p = out_dir / fname
        assert p.exists(), f"Missing {fname}"
        assert p.stat().st_size > 5_000, f"{fname} unexpectedly small ({p.stat().st_size} bytes)"
        assert p in artifacts.values()

    html_path = out_dir / "report.html"
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    for d in decisions:
        assert d.unit_name in html_text
        assert d.action_summary in html_text

    # Also ensure rendering works cleanly when optional sections are None.
    minimal_dir = tmp_path / "charts_minimal"
    min_artifacts = render_diagnostic_charts(report=report, decisions=decisions, out_dir=minimal_dir)
    for fname in expected_pngs:
        assert (minimal_dir / fname).exists()
        assert (minimal_dir / fname).stat().st_size > 5_000
    assert (minimal_dir / "report.html").exists()
    assert len(min_artifacts) == 5


def test_sensitivity_handles_tied_dense_model(tiny_dense_tied_dir: Path, tmp_path: Path) -> None:
    # Clone tiny_dense_tied_dir and inject an outlier channel into tied embed/lm_head weights.
    model_dir = tmp_path / "tied_outlier"
    shutil.copytree(tiny_dense_tied_dir, model_dir)
    index_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    emb_shard = index_data["weight_map"]["model.embed_tokens.weight"]
    shard_path = model_dir / emb_shard
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    w_emb = tensors["model.embed_tokens.weight"].to(torch.float32).clone()
    w_emb[:, 0] = w_emb[:, 0] * 50.0 + 2.5
    tensors["model.embed_tokens.weight"] = w_emb.to(torch.bfloat16)
    save_file(tensors, shard_path)

    topo = parse_topology(model_dir)
    loader = LazyShardLoader(model_dir, topo, DecoderRegistry())
    dist_ctx = DistContext()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
        cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
        profiler=StageProfiler(),
        dist_ctx=dist_ctx,
    )
    base_recipe = Recipe(model_path=str(model_dir), output_dir=str(tmp_path / "out"))
    calib_tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    report_base = run_sensitivity_diagnosis(engine, loader, base_recipe, calib_tokens, top_k_e2e=3)
    assert any(m.unit_name == "lm_head" for m in report_base.unit_metrics)
    assert "lm_head" in report_base.topk_e2e
    lm_base = next(m for m in report_base.unit_metrics if m.unit_name == "lm_head")
    assert lm_base.mu_ratio_max_mean > 20.0

    # Applying a unit_local rotation override to tied lm_head must apply online rotation and smooth outliers.
    rot_recipe = base_recipe.model_copy(
        update={
            "overrides": [
                OverrideRule(
                    pattern="lm_head",
                    scheme=QuantScheme(w_bits=8, w_strategy="channel", group_size=None, a_bits=8, a_type="int"),
                    transform=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="auto_fuse_or_online"),
                )
            ]
        }
    )
    report_rot = run_sensitivity_diagnosis(engine, loader, rot_recipe, calib_tokens, top_k_e2e=3)
    lm_rot = next(m for m in report_rot.unit_metrics if m.unit_name == "lm_head")
    assert lm_rot.mu_ratio_max_mean < lm_base.mu_ratio_max_mean
    assert lm_rot.output_cosine > 0.90
    assert (lm_rot.e2e_kl_div or 0.0) <= (lm_base.e2e_kl_div or 0.0) + 1e-6


def test_stage0_transform_and_decoder_r2_r3_metrics_consistency(
    tiny_moe_bf16_dir: Path, tmp_path: Path
) -> None:
    model_dir = _clone_and_perturb_tiny_moe(tiny_moe_bf16_dir, tmp_path / "perturbed_s0")
    topo = parse_topology(model_dir)
    loader = LazyShardLoader(model_dir, topo, DecoderRegistry())
    dist_ctx = DistContext()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
        cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
        profiler=StageProfiler(),
        dist_ctx=dist_ctx,
    )
    calib_tokens = torch.tensor([[1, 5, 13, 27, 42, 64]], dtype=torch.long)

    # 1. Stage-0 R1 transform must be applied during sensitivity diagnosis and smooth lm_head outlier.
    plain_recipe = Recipe(model_path=str(model_dir), output_dir=str(tmp_path / "out1"))
    s0_recipe = plain_recipe.model_copy(
        update={
            "stage0_transform": TransformConfig(
                method="hadamard", scope="stage0_global", block_size=64, mode="offline_only"
            )
        }
    )
    rep_plain = run_sensitivity_diagnosis(engine, loader, plain_recipe, calib_tokens, top_k_e2e=2)
    rep_s0 = run_sensitivity_diagnosis(engine, loader, s0_recipe, calib_tokens, top_k_e2e=2)
    lm_plain = next(m for m in rep_plain.unit_metrics if m.unit_name == "lm_head")
    lm_s0 = next(m for m in rep_s0.unit_metrics if m.unit_name == "lm_head")
    assert lm_s0.mu_ratio_max_mean < lm_plain.mu_ratio_max_mean
    assert (lm_s0.e2e_kl_div or 0.0) < (lm_plain.e2e_kl_div or 1.0)

    # 2. Decoder unit_local R2/R3/R4 rotation (both auto_fuse_or_online and online_only)
    # must measure v_proj and kv_cache in the rotated basis (cosine > 0.90, not near-zero).
    for rot_mode in ("auto_fuse_or_online", "online_only"):
        dec_rot_recipe = Recipe(
            model_path=str(model_dir),
            output_dir=str(tmp_path / f"out_{rot_mode}"),
            kv_cache=KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="head"),
            overrides=[
                OverrideRule(
                    pattern="model.layers.0",
                    transform=TransformConfig(
                        method="hadamard", scope="unit_local", block_size=32, mode=rot_mode  # type: ignore[arg-type]
                    ),
                )
            ],
        )
        rep_dec = run_sensitivity_diagnosis(engine, loader, dec_rot_recipe, calib_tokens, top_k_e2e=1)
        l0 = next(m for m in rep_dec.unit_metrics if m.unit_name == "model.layers.0")
        assert l0.submodule_metrics["v_proj"]["output_cosine"] > 0.90
        assert l0.submodule_metrics["kv_cache"]["output_cosine"] > 0.90


def test_block_kv_fake_quant_handles_non_divisible_head_dim_and_viz_scales_above_1(tmp_path: Path) -> None:
    # Non-divisible head_dim=40 with block_shape=[8, 16] must pad and slice cleanly without error.
    kv_t = torch.randn(2, 5, 2 * 40, dtype=torch.float32)
    kv_cfg = KVCacheConfig(bits=8, type="int", strategy="block", block_shape=[8, 16])
    deq = _fake_quant_kv_tensor(kv_t, kv_cfg, num_kv_heads=2, head_dim=40)
    assert deq.shape == kv_t.shape
    assert torch.isfinite(deq).all()

    # Chart 1 high_weight_err callout & Chart 3 percentage/PPL scores > 1.05.
    from quantools.diagnostics.visualizer import _render_chart1_png, _render_chart3_png
    from matplotlib.figure import Figure

    metrics = [
        UnitMetrics("model.layers.0", 6.0, 4.0, 3.0, 0.12, 18.0, 0.002, 0.996, 22.0, e2e_kl_div=0.01),
        UnitMetrics("model.layers.1", 8.5, 5.2, 4.0, 0.44, 7.2, 0.050, 0.920, 10.0, e2e_kl_div=None),
        UnitMetrics("lm_head", 40.0, 18.0, 30.0, 0.30, 10.5, 0.080, 0.900, 9.5, e2e_kl_div=0.18),
    ]
    report = DiagnosticReport(unit_metrics=metrics, component_matrix={"q_proj": {"model.layers.0": 0.12}}, topk_e2e={})
    base_recipe = Recipe(model_path="/models/tiny", output_dir=str(tmp_path), defaults=QuantScheme(w_bits=4))
    _, decisions = generate_adaptive_recipe(base_recipe, report)
    assert any(d.unit_name == "model.layers.1" and d.anomaly_type == "high_weight_err" for d in decisions)

    # Verify Chart 1 and Chart 3 render with percentage scores > 1.05 (e.g. 89.0 vs 85.5) and zero warnings.
    eval_pct = {
        "baseline": {"gsm8k_pct": 89.0, "mmlu_pct": 78.2},
        "quantized": {"gsm8k_pct": 85.5, "mmlu_pct": 75.8},
        "patched": {"gsm8k_pct": 88.6, "mmlu_pct": 77.9},
    }
    artifacts = render_diagnostic_charts(report, decisions, tmp_path / "viz_pct", eval_comparison=eval_pct)
    for path in artifacts.values():
        assert path.exists()

    # Explicitly assert Chart 3 left axis ylim accommodates scores > 1.05 rather than clipping at 1.05.
    captured_figs: list[Figure] = []

    import quantools.diagnostics.visualizer as viz_mod
    orig_fn = viz_mod._save_fig
    try:
        viz_mod._save_fig = lambda fig, p: (captured_figs.append(fig), orig_fn(fig, p))[1]
        _render_chart1_png(report, decisions, tmp_path / "c1_check.png")
        _render_chart3_png(report, decisions, tmp_path / "c3_check.png", eval_comparison=eval_pct)
    finally:
        viz_mod._save_fig = orig_fn

    c1_fig, c3_fig = captured_figs[0], captured_figs[1]
    # Chart 1 high_weight_err annotation is anchored onto Panel 2's Weight Rel-L2 axis (ax2_r = axes[4]).
    ax2_r_texts = [t.get_text() for t in c1_fig.axes[4].texts]
    assert any("model.layers.1" in txt for txt in ax2_r_texts)
    # Chart 3 left axis ylim must exceed 89.0 * 1.15 (> 100), never clipped at 1.05.
    assert c3_fig.axes[0].get_ylim()[1] >= 89.0 * 1.1


def test_eval_feedback_zero_overlap_error_and_upsert_override_preserves_fields() -> None:
    # Important #8a: zero overlap between eval_gate.metrics and eval_results raises ValueError
    recipe_typo = Recipe(
        model_path="/models/tiny",
        output_dir="/runs/out",
        eval_gate=EvalGateConfig(max_drop=0.015, metrics=["nonexistent_metric_typo"]),
    )
    report = DiagnosticReport(
        unit_metrics=[
            UnitMetrics("model.layers.0", 5.0, 4.0, 3.0, 0.1, 20.0, 0.001, 0.99, 25.0, e2e_kl_div=0.01),
        ],
        component_matrix={},
        topk_e2e={},
    )
    with pytest.raises(ValueError, match="nonexistent_metric_typo"):
        apply_eval_feedback(
            recipe_typo,
            report,
            {"baseline": {"gsm8k": 0.9}, "quantized": {"gsm8k": 0.4}},
        )

    # Important #8b: _upsert_override merges onto existing OverrideRule without dropping kv_cache/transform/ignore_mode
    from quantools.diagnostics.policy import _upsert_override

    existing = OverrideRule(
        pattern="model.layers.2",
        scheme=QuantScheme(w_bits=4, a_bits=8, group_size=128),
        kv_cache=KVCacheConfig(bits=8, strategy="channel"),
        transform=TransformConfig(method="hadamard", block_size=32),
        ignore_mode="upcast_bf16",
    )
    incoming = OverrideRule(
        pattern="model.layers.2",
        scheme=QuantScheme(w_bits=8, w_strategy="channel", group_size=None),
        reason="Round 1 patch",
    )
    merged_list = _upsert_override([existing], incoming)
    assert len(merged_list) == 1
    m_rule = merged_list[0]
    assert m_rule.scheme is not None and m_rule.scheme.w_bits == 8 and m_rule.scheme.a_bits == 8
    assert m_rule.kv_cache is not None and m_rule.kv_cache.strategy == "channel"
    assert m_rule.transform is not None and m_rule.transform.method == "hadamard"
    assert m_rule.ignore_mode == "upcast_bf16"
    assert m_rule.reason == "Round 1 patch"


def test_replay_vram_scaling_skips_y_fp_and_clears_weights_before_tail(
    tiny_moe_bf16_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quantools.diagnostics.sensitivity as sens_mod

    topo = parse_topology(tiny_moe_bf16_dir)
    loader = LazyShardLoader(tiny_moe_bf16_dir, topo, DecoderRegistry())
    dist_ctx = DistContext()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
        cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
        profiler=StageProfiler(),
        dist_ctx=dist_ctx,
    )
    recipe = Recipe(model_path=str(tiny_moe_bf16_dir), output_dir=str(tmp_path / "out"))
    calib_tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # 1. _run_unit_forward with collect_metrics=False, run_quantized=True calls _linear_op ONLY ONCE on lm_head (no y_fp!)
    lm_unit = next(u for u in topo.units if u.kind == "lm_head")
    lm_w = loader.load_unit_tensors(lm_unit, decode=True)
    x_hidden = torch.randn(1, 4, topo.hidden_size, dtype=torch.bfloat16)
    linear_calls: list[bool] = []
    orig_linear_op = sens_mod._linear_op

    def _spy_linear_op(*args: object, **kwargs: object):
        linear_calls.append(kwargs.get("scheme") is not None)
        return orig_linear_op(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sens_mod, "_linear_op", _spy_linear_op)
    sens_mod._run_unit_forward(
        lm_unit,
        lm_w,
        sens_mod.ActivationBatch(hidden_states=x_hidden),
        recipe,
        num_kv_heads=topo.num_kv_heads,
        head_dim=topo.head_dim,
        collect_metrics=False,
        run_quantized=True,
    )
    assert linear_calls == [True]
    monkeypatch.setattr(sens_mod, "_linear_op", orig_linear_op)

    # 2. run_sensitivity_diagnosis clears current-layer weights BEFORE loading tail layers in _replay_worker
    load_events: list[str] = []
    orig_load = loader.load_unit_tensors
    kept_dicts: list[dict[str, torch.Tensor]] = []
    orig_fwd = sens_mod._run_unit_forward

    def _spy_load(unit, *args, **kwargs):
        res = orig_load(unit, *args, **kwargs)
        load_events.append(f"load:{unit.name}")
        return res

    def _spy_fwd(unit, weights, *args, **kwargs):
        if kwargs.get("run_quantized") is True and kwargs.get("collect_metrics") is False:
            kept_dicts.append(weights)
        elif kept_dicts:
            # By the time _replay_tail runs downstream units, current-layer weights must already be cleared!
            assert all(len(d) == 0 for d in kept_dicts)
        return orig_fwd(unit, weights, *args, **kwargs)

    monkeypatch.setattr(loader, "load_unit_tensors", _spy_load)
    monkeypatch.setattr(sens_mod, "_run_unit_forward", _spy_fwd)
    run_sensitivity_diagnosis(engine, loader, recipe, calib_tokens, top_k_e2e=2)
    assert len(kept_dicts) > 0


