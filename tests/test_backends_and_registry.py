from __future__ import annotations

import builtins
import sys
import types
from typing import Any

import pytest
import torch

from quantools.backends import (
    DEFAULT_REGISTRY,
    AutoRoundBackend,
    BackendRegistry,
    LayerQuantBackend,
    LLMCompressorBackend,
    NativeRTNBackend,
    fake_quantize_tensor,
)
from quantools.backends.native import list_native_backends, register_native_backend
from quantools.schema.recipe import (
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    ResolvedModuleConfig,
    TransformConfig,
    resolve_unit_config,
)
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult, TensorRef


def _make_decoder_unit(num_experts: int = 0) -> tuple[LayerUnit, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(123)
    h, inter, kv_dim = 64, 64, 32

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    weights: dict[str, torch.Tensor] = {
        "model.layers.0.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": randn(h, h),
        "model.layers.0.self_attn.k_proj.weight": randn(kv_dim, h),
        "model.layers.0.self_attn.v_proj.weight": randn(kv_dim, h),
        "model.layers.0.self_attn.o_proj.weight": randn(h, h),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": randn(max(num_experts, 2), h),
        "model.layers.0.mlp.shared_experts.gate_proj.weight": randn(inter, h),
        "model.layers.0.mlp.shared_experts.up_proj.weight": randn(inter, h),
        "model.layers.0.mlp.shared_experts.down_proj.weight": randn(h, inter),
    }
    tensor_refs = {k: TensorRef(key=k, shard_file="shard0.safetensors") for k in weights}
    moe_experts: dict[int, dict[str, TensorRef]] = {}
    for eid in range(num_experts):
        exp_keys = {
            f"model.layers.0.mlp.experts.{eid}.gate_proj.weight": randn(inter, h),
            f"model.layers.0.mlp.experts.{eid}.up_proj.weight": randn(inter, h),
            f"model.layers.0.mlp.experts.{eid}.down_proj.weight": randn(h, inter),
        }
        weights.update(exp_keys)
        moe_experts[eid] = {k: TensorRef(key=k, shard_file="shard0.safetensors") for k in exp_keys}

    unit = LayerUnit(
        index=0,
        name="model.layers.0",
        kind="decoder",
        tensor_refs=tensor_refs,
        moe_experts=moe_experts,
    )
    return unit, weights


def test_registry_override_with_custom_native_fast_path() -> None:
    assert {"native_rtn", "llm_compressor", "auto_round"}.issubset(set(DEFAULT_REGISTRY.list_backends()))

    calls: list[str] = []

    class CustomNativeGPTQ:
        name = "native_gptq"

        def quantize_unit(
            self,
            unit: LayerUnit,
            weights: dict[str, torch.Tensor],
            calib_inputs: ActivationBatch | None,
            unit_cfg: ResolvedModuleConfig | dict[str, ResolvedModuleConfig],
            dist_ctx: DistContext | None = None,
        ) -> QuantizedUnitResult:
            calls.append(unit.name)
            return QuantizedUnitResult(
                unit_name=unit.name,
                tensors={k: v.clone() for k, v in weights.items()},
                config_groups=[{"group_name": "custom_gptq", "targets": [unit.name], "format": "pack-quantized"}],
            )

    local_reg = BackendRegistry()
    assert {"native_rtn", "llm_compressor", "auto_round"}.issubset(set(local_reg.list_backends()))
    register_native_backend("native_gptq", CustomNativeGPTQ, registry=local_reg)
    assert "native_gptq" in local_reg.list_backends()
    assert "native_gptq" in list_native_backends()

    recipe = Recipe(
        model_path="/tmp/model",
        output_dir="/tmp/out",
        overrides=[
            OverrideRule(
                pattern="*.experts.*",
                scheme=QuantScheme(backend="native_gptq", algorithm="gptq", w_bits=4, group_size=32),
            )
        ],
    )
    resolved = resolve_unit_config(recipe, "model.layers.0", "model.layers.0.mlp.experts.1.gate_proj")
    backend = local_reg.get(resolved.scheme.backend)
    assert isinstance(backend, LayerQuantBackend)
    assert isinstance(backend, CustomNativeGPTQ)

    unit, weights = _make_decoder_unit(num_experts=2)
    res = backend.quantize_unit(unit, weights, None, resolved, DistContext())
    assert calls == ["model.layers.0"]
    assert res.config_groups[0]["group_name"] == "custom_gptq"

    with pytest.raises(KeyError, match="nonexistent_backend"):
        local_reg.get("nonexistent_backend")


def test_native_rtn_backend_combos_w4a16_w4a8_w8a8_fp8() -> None:
    torch.manual_seed(7)
    x_2d = torch.randn(16, 64, dtype=torch.bfloat16) * 0.2
    x_odd = torch.randn(12, 40, dtype=torch.bfloat16) * 0.2
    x_zero = torch.zeros(8, 32, dtype=torch.bfloat16)

    # Direct fake_quantize_tensor coverage across weight & activation modes
    schemes = [
        QuantScheme(w_bits=4, w_type="int", w_symmetric=True, w_strategy="group", group_size=32),
        QuantScheme(w_bits=4, w_type="int", w_symmetric=False, w_strategy="group", group_size=32),
        QuantScheme(w_bits=8, w_type="int", w_symmetric=True, w_strategy="channel"),
        QuantScheme(w_bits=8, w_type="float", w_float_dtype="fp8_e4m3", w_strategy="tensor"),
        QuantScheme(w_bits=8, w_type="float", w_float_dtype="fp8_e5m2", w_strategy="channel"),
        QuantScheme(w_bits=4, w_type="float", w_float_dtype="fp4_e2m1", w_strategy="group", group_size=32),
    ]
    for s in schemes:
        fq = fake_quantize_tensor(x_2d, s)
        assert fq.shape == x_2d.shape
        assert fq.dtype == x_2d.dtype
        assert torch.isfinite(fq).all()
        fq_zero = fake_quantize_tensor(x_zero, s)
        assert torch.isfinite(fq_zero).all()
        assert torch.equal(fq_zero, torch.zeros_like(x_zero))

    # Non-divisible group_size shape should succeed cleanly
    fq_odd = fake_quantize_tensor(
        x_odd, QuantScheme(w_bits=4, w_type="int", w_symmetric=False, w_strategy="group", group_size=32)
    )
    assert fq_odd.shape == x_odd.shape
    assert torch.isfinite(fq_odd).all()

    # Activation fake quantization (FP8 token + INT8 tensor + FP4 token)
    act = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    for act_scheme in [
        QuantScheme(w_bits=4, a_bits=8, a_type="float", a_strategy="token"),
        QuantScheme(w_bits=8, a_bits=8, a_type="int", a_symmetric=False, a_strategy="tensor"),
        QuantScheme(w_bits=4, w_type="float", w_float_dtype="fp4_e2m1", a_bits=4, a_type="float", a_strategy="token"),
    ]:
        act_q = fake_quantize_tensor(act, act_scheme, is_activation=True)
        assert act_q.shape == act.shape
        assert torch.isfinite(act_q).all()

    # Full NativeRTNBackend.quantize_unit tests across W4A16, W4A8, W8A8 (static & dynamic), FP8, W4A4
    backend = NativeRTNBackend()
    unit, weights = _make_decoder_unit(num_experts=0)
    calib = ActivationBatch(hidden_states=torch.randn(2, 8, 64, dtype=torch.bfloat16) * 0.1)

    # 1. W4A16 group=32
    cfg_w4a16 = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(w_bits=4, w_type="int", w_symmetric=True, w_strategy="group", group_size=32),
    )
    res_w4a16 = backend.quantize_unit(unit, weights, calib, cfg_w4a16, DistContext())
    q_scale = res_w4a16.tensors["model.layers.0.self_attn.q_proj.weight_scale"]
    assert q_scale.shape == (64, 2)
    assert res_w4a16.tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.int8
    assert res_w4a16.config_groups[0]["format"] == "pack-quantized"

    # 2. W4A8 (int4 group=32 + fp8 token)
    cfg_w4a8 = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            w_bits=4, w_type="int", w_strategy="group", group_size=32, a_bits=8, a_type="float", a_dynamic=True, a_strategy="token"
        ),
    )
    res_w4a8 = backend.quantize_unit(unit, weights, calib, cfg_w4a8, DistContext())
    assert res_w4a8.config_groups[0]["input_activations"]["type"] == "float"
    assert res_w4a8.config_groups[0]["input_activations"]["dynamic"] is True

    # 3. W8A8 (int8 channel + int8 static) + KV cache head + rotation
    cfg_w8a8 = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            w_bits=8, w_type="int", w_strategy="channel", a_bits=8, a_type="int", a_dynamic=False, a_strategy="tensor"
        ),
        kv_cache=KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="head"),
        transform=TransformConfig(method="hadamard", scope="unit_local", block_size=16, mode="auto_fuse_or_online"),
    )
    res_w8a8 = backend.quantize_unit(unit, weights, calib, cfg_w8a8, DistContext(), num_kv_heads=2, head_dim=16)
    assert res_w8a8.tensors["model.layers.0.self_attn.q_proj.weight_scale"].shape == (64, 1)
    assert res_w8a8.tensors["model.layers.0.self_attn.q_proj.input_scale"].shape == (1,)
    assert res_w8a8.config_groups[0]["format"] == "int-quantized"
    assert res_w8a8.kv_scheme is not None
    assert res_w8a8.tensors["model.layers.0.self_attn.k_scale"].shape == (2,)
    assert res_w8a8.tensors["model.layers.0.self_attn.v_scale"].shape == (2,)
    assert len(res_w8a8.online_transforms) > 0 or len(res_w8a8.fused_records) > 0

    # 3b. Per-module heterogeneous unit_cfg (e.g. ignored mlp.gate + W8A8 q_proj + W4A16 others)
    per_mod_cfg = {
        "default": cfg_w4a16,
        "model.layers.0.self_attn.q_proj": ResolvedModuleConfig(
            unit_name=unit.name,
            module_name="model.layers.0.self_attn.q_proj",
            scheme=QuantScheme(w_bits=8, w_type="int", w_strategy="channel"),
        ),
        "model.layers.0.mlp.gate": ResolvedModuleConfig(
            unit_name=unit.name,
            module_name="model.layers.0.mlp.gate",
            scheme=QuantScheme(ignore=True),
            ignore_mode="upcast_bf16",
        ),
    }
    res_het = backend.quantize_unit(unit, weights, calib, per_mod_cfg, DistContext())
    assert res_het.ignore_mode == "upcast_bf16"
    assert "model.layers.0.mlp.gate.weight_scale" not in res_het.tensors
    assert res_het.tensors["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16
    all_targets = [t for g in res_het.config_groups for t in g["targets"]]
    assert len(all_targets) == len(set(all_targets))
    assert {g["format"] for g in res_het.config_groups} == {"pack-quantized", "int-quantized", "dense"}

    # 4. FP8 (float8_e4m3fn)
    cfg_fp8 = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(w_bits=8, w_type="float", w_float_dtype="fp8_e4m3", w_strategy="channel"),
    )
    res_fp8 = backend.quantize_unit(unit, weights, calib, cfg_fp8, DistContext())
    assert res_fp8.tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert res_fp8.config_groups[0]["format"] == "float-quantized"

    # 5. W4A4 (FP4 E2M1)
    cfg_w4a4 = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            w_bits=4, w_type="float", w_float_dtype="fp4_e2m1", w_strategy="group", group_size=32, a_bits=4, a_type="float"
        ),
    )
    res_w4a4 = backend.quantize_unit(unit, weights, calib, cfg_w4a4, DistContext())
    assert res_w4a4.tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.uint8
    assert res_w4a4.config_groups[0]["format"] == "pack-quantized"

    for res in (res_w4a16, res_w4a8, res_w8a8, res_fp8, res_w4a4):
        for k, t in res.tensors.items():
            if t.is_floating_point():
                assert torch.isfinite(t.to(torch.float32)).all(), f"Non-finite tensor {k}"


def _install_fake_llmcompressor(
    monkeypatch: pytest.MonkeyPatch,
    observed_modules: list[str],
    observed_kwargs: list[dict[str, Any]],
) -> None:
    root = types.ModuleType("llmcompressor")

    def forbidden_oneshot(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("llmcompressor.oneshot() must NEVER be called!")

    root.oneshot = forbidden_oneshot  # type: ignore[attr-defined]

    modifiers_pkg = types.ModuleType("llmcompressor.modifiers")
    quant_pkg = types.ModuleType("llmcompressor.modifiers.quantization")
    awq_pkg = types.ModuleType("llmcompressor.modifiers.awq")
    sq_pkg = types.ModuleType("llmcompressor.modifiers.smoothquant")

    class _BaseMockModifier:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            observed_kwargs.append({"cls": type(self).__name__, **kwargs})

        def quantize_module(self, module: torch.nn.Module, inputs: torch.Tensor | None = None) -> None:
            mod_id = getattr(module, "module_name", "")
            for name, sub in module.named_modules():
                if isinstance(sub, torch.nn.Linear):
                    if inputs is not None and inputs.shape[0] == 0:
                        raise ZeroDivisionError("Simulated Hessian division by zero on 0-token input!")
                    observed_modules.append(mod_id or name)

    class GPTQModifier(_BaseMockModifier):
        pass

    class QuantizationModifier(_BaseMockModifier):
        pass

    class AWQModifier(_BaseMockModifier):
        pass

    class SmoothQuantModifier(_BaseMockModifier):
        pass

    quant_pkg.GPTQModifier = GPTQModifier  # type: ignore[attr-defined]
    quant_pkg.QuantizationModifier = QuantizationModifier  # type: ignore[attr-defined]
    awq_pkg.AWQModifier = AWQModifier  # type: ignore[attr-defined]
    sq_pkg.SmoothQuantModifier = SmoothQuantModifier  # type: ignore[attr-defined]
    modifiers_pkg.quantization = quant_pkg  # type: ignore[attr-defined]
    modifiers_pkg.awq = awq_pkg  # type: ignore[attr-defined]
    modifiers_pkg.smoothquant = sq_pkg  # type: ignore[attr-defined]
    root.modifiers = modifiers_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "llmcompressor", root)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers", modifiers_pkg)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers.quantization", quant_pkg)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers.awq", awq_pkg)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers.smoothquant", sq_pkg)


def _install_fake_auto_round(
    monkeypatch: pytest.MonkeyPatch,
    observed_calls: list[dict[str, Any]],
) -> None:
    ar_pkg = types.ModuleType("auto_round")

    class AutoRound:
        def __init__(self, model: torch.nn.Module, **kwargs: Any) -> None:
            self.model = model
            self.kwargs = kwargs
            for name, _ in model.named_modules():
                if "experts.2" in name:
                    raise ZeroDivisionError("AutoRound must not be called on 0-token expert 2!")
            observed_calls.append({"model": model, **kwargs})

        def quantize(self) -> tuple[torch.nn.Module, dict[str, Any]]:
            dataloader = self.kwargs.get("dataloader") or []
            assert len(dataloader) > 0, "AutoRound must receive calibration activations via dataloader"
            with torch.no_grad():
                for batch in dataloader:
                    out = self.model(batch)
                    assert torch.isfinite(out.to(torch.float32)).all()
            return self.model, {}

    ar_pkg.AutoRound = AutoRound  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "auto_round", ar_pkg)


def test_zero_token_moe_expert_falls_back_to_rtn_without_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    unit, weights = _make_decoder_unit(num_experts=4)
    hidden = torch.randn(4, 64, dtype=torch.bfloat16) * 0.1
    # Expert 2 has 0 routed tokens!
    calib = ActivationBatch(
        hidden_states=hidden,
        router_indices={
            0: torch.tensor([0, 1], dtype=torch.long),
            1: torch.tensor([1, 2], dtype=torch.long),
            2: torch.tensor([], dtype=torch.long),
            3: torch.tensor([0, 2, 3], dtype=torch.long),
        },
    )

    # 1. NativeRTNBackend with static activation quantization
    rtn_cfg = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            backend="native_rtn",
            w_bits=4,
            w_strategy="group",
            group_size=32,
            a_bits=8,
            a_type="int",
            a_dynamic=False,
            a_strategy="tensor",
        ),
    )
    res_rtn = NativeRTNBackend().quantize_unit(unit, weights, calib, rtn_cfg, DistContext())
    assert any("expert 2" in w.lower() for w in res_rtn.warnings)
    assert "model.layers.0.mlp.experts.2.gate_proj.weight" in res_rtn.tensors
    assert "model.layers.0.mlp.experts.2.gate_proj.weight_scale" in res_rtn.tensors
    for k, t in res_rtn.tensors.items():
        if t.is_floating_point():
            assert torch.isfinite(t.to(torch.float32)).all(), f"Non-finite RTN tensor {k}"

    # 2. LLMCompressorBackend with GPTQ & AWQ
    obs_lc_mods: list[str] = []
    obs_lc_kwargs: list[dict[str, Any]] = []
    _install_fake_llmcompressor(monkeypatch, obs_lc_mods, obs_lc_kwargs)
    for algo in ("gptq", "awq"):
        obs_lc_mods.clear()
        lc_cfg = ResolvedModuleConfig(
            unit_name=unit.name,
            module_name=unit.name,
            scheme=QuantScheme(backend="llm_compressor", algorithm=algo, w_bits=4, group_size=32),
        )
        res_lc = LLMCompressorBackend().quantize_unit(unit, weights, calib, lc_cfg, DistContext())
        assert any("expert 2" in w.lower() for w in res_lc.warnings)
        assert any("experts.0" in m for m in obs_lc_mods)
        assert not any("experts.2" in m for m in obs_lc_mods)
        assert "model.layers.0.mlp.experts.2.down_proj.weight" in res_lc.tensors
        assert "model.layers.0.mlp.experts.2.down_proj.weight_scale" in res_lc.tensors
        for k, t in res_lc.tensors.items():
            if t.is_floating_point():
                assert torch.isfinite(t.to(torch.float32)).all(), f"Non-finite {algo} tensor {k}"

    # 3. AutoRoundBackend
    obs_ar_calls: list[dict[str, Any]] = []
    _install_fake_auto_round(monkeypatch, obs_ar_calls)
    ar_cfg = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            backend="auto_round",
            algorithm="auto_round",
            w_bits=4,
            group_size=32,
            extra={"iters": 10, "lr": 1e-3, "enable_minmax_tuning": True},
        ),
    )
    res_ar = AutoRoundBackend().quantize_unit(unit, weights, calib, ar_cfg, DistContext())
    assert any("expert 2" in w.lower() for w in res_ar.warnings)
    assert "model.layers.0.mlp.experts.2.up_proj.weight" in res_ar.tensors
    assert "model.layers.0.mlp.experts.2.up_proj.weight_scale" in res_ar.tensors
    for k, t in res_ar.tensors.items():
        if t.is_floating_point():
            assert torch.isfinite(t.to(torch.float32)).all(), f"Non-finite AutoRound tensor {k}"


def test_llm_compressor_and_auto_round_adapters_contract_with_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    unit, weights = _make_decoder_unit(num_experts=0)
    calib = ActivationBatch(hidden_states=torch.randn(2, 4, 64, dtype=torch.bfloat16) * 0.1)

    # 1. Verify actionable ImportError when uninstalled
    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("llmcompressor") or name.startswith("auto_round"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "llmcompressor", raising=False)
    monkeypatch.delitem(sys.modules, "auto_round", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(ImportError, match="pip install.*llmcompressor"):
        LLMCompressorBackend().quantize_unit(
            unit,
            weights,
            calib,
            ResolvedModuleConfig(
                unit_name=unit.name,
                module_name=unit.name,
                scheme=QuantScheme(backend="llm_compressor", algorithm="gptq"),
            ),
            DistContext(),
        )

    with pytest.raises(ImportError, match="pip install.*auto-round"):
        AutoRoundBackend().quantize_unit(
            unit,
            weights,
            calib,
            ResolvedModuleConfig(
                unit_name=unit.name,
                module_name=unit.name,
                scheme=QuantScheme(backend="auto_round", algorithm="auto_round"),
            ),
            DistContext(),
        )

    monkeypatch.setattr(builtins, "__import__", real_import)

    # 2. Verify llm-compressor per-unit invocation across rtn/gptq/awq/fp8/smoothquant (never oneshot)
    obs_lc_mods: list[str] = []
    obs_lc_kwargs: list[dict[str, Any]] = []
    _install_fake_llmcompressor(monkeypatch, obs_lc_mods, obs_lc_kwargs)

    for algo, extra_scheme in [
        ("rtn", {"w_bits": 4, "group_size": 32}),
        ("gptq", {"w_bits": 4, "group_size": 32, "extra": {"dampening_frac": 0.02}}),
        ("awq", {"w_bits": 4, "group_size": 32}),
        ("fp8", {"w_bits": 8, "w_type": "float", "w_float_dtype": "fp8_e4m3", "w_strategy": "channel"}),
        ("smoothquant", {"w_bits": 8, "a_bits": 8, "a_type": "int", "w_strategy": "channel", "extra": {"smoothing_strength": 0.5}}),
    ]:
        obs_lc_mods.clear()
        obs_lc_kwargs.clear()
        cfg = ResolvedModuleConfig(
            unit_name=unit.name,
            module_name=unit.name,
            scheme=QuantScheme(backend="llm_compressor", algorithm=algo, **extra_scheme),
        )
        res = LLMCompressorBackend().quantize_unit(unit, weights, calib, cfg, DistContext())
        assert res.unit_name == unit.name
        assert len(obs_lc_mods) > 0
        assert len(obs_lc_kwargs) > 0
        for kw in obs_lc_kwargs:
            for forbidden in ("module_name", "w_type", "w_float_dtype", "a_bits", "a_type", "a_symmetric", "a_dynamic", "a_strategy"):
                assert forbidden not in kw
            if algo == "smoothquant":
                assert "smoothing_strength" in kw
            else:
                assert kw["targets"] == ["Linear"]
                assert "config_groups" in kw
        assert len(res.config_groups) >= 1

    # 3. Verify auto-round hyperparameter forwarding & calibration activation delivery
    obs_ar_calls: list[dict[str, Any]] = []
    _install_fake_auto_round(monkeypatch, obs_ar_calls)
    ar_cfg = ResolvedModuleConfig(
        unit_name=unit.name,
        module_name=unit.name,
        scheme=QuantScheme(
            backend="auto_round",
            algorithm="auto_round",
            w_bits=4,
            w_symmetric=False,
            w_strategy="group",
            group_size=32,
            extra={"iters": 50, "lr": 5e-3, "enable_minmax_tuning": False, "batch_size": 4},
        ),
    )
    res_ar = AutoRoundBackend().quantize_unit(unit, weights, calib, ar_cfg, DistContext())
    assert res_ar.unit_name == unit.name
    assert len(obs_ar_calls) == 1
    call_kw = obs_ar_calls[0]
    assert call_kw["bits"] == 4
    assert call_kw["group_size"] == 32
    assert call_kw["sym"] is False
    assert call_kw["iters"] == 50
    assert call_kw["lr"] == 5e-3
    assert call_kw["enable_minmax_tuning"] is False
    assert call_kw["batch_size"] == 4
    assert "dataloader" in call_kw and len(call_kw["dataloader"]) == 1

    # 4. Verify AutoRoundBackend honors heterogeneous per-module unit_cfg overrides
    obs_ar_calls.clear()
    het_ar_cfg = {
        "default": ar_cfg,
        "model.layers.0.self_attn.q_proj": ResolvedModuleConfig(
            unit_name=unit.name,
            module_name="model.layers.0.self_attn.q_proj",
            scheme=QuantScheme(
                backend="auto_round",
                algorithm="auto_round",
                w_bits=8,
                w_symmetric=True,
                w_strategy="group",
                group_size=64,
                extra={"iters": 20},
            ),
        ),
        "model.layers.0.mlp.shared_experts.gate_proj": ResolvedModuleConfig(
            unit_name=unit.name,
            module_name="model.layers.0.mlp.shared_experts.gate_proj",
            scheme=QuantScheme(
                backend="auto_round",
                algorithm="auto_round",
                w_bits=4,
                w_symmetric=True,
                w_strategy="group",
                group_size=16,
                extra={"iters": 30},
            ),
        ),
    }
    res_het_ar = AutoRoundBackend().quantize_unit(unit, weights, calib, het_ar_cfg, DistContext())
    assert len(obs_ar_calls) == 3
    called_pairs = {(c["bits"], c["group_size"], c["iters"]) for c in obs_ar_calls}
    assert called_pairs == {(4, 32, 50), (8, 64, 20), (4, 16, 30)}
    assert res_het_ar.tensors["model.layers.0.self_attn.q_proj.weight_scale"].shape == (64, 1)
    assert res_het_ar.tensors["model.layers.0.mlp.shared_experts.gate_proj.weight_scale"].shape == (64, 4)
    assert len(res_het_ar.config_groups) == 3
