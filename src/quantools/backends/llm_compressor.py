from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from quantools.backends.native_rtn import (
    _extract_primary_unit_cfg,
    build_config_groups,
    calibrate_activation_scale,
    extract_expert_id,
    handle_ignored_or_aux_tensor,
    maybe_apply_unit_rotation,
    maybe_calibrate_kv_cache,
    quantize_weight_rtn,
    resolve_backend_calibration_input,
    resolve_module_cfg,
    slice_expert_activations,
)
from quantools.schema.recipe import QuantScheme, ResolvedModuleConfig
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult

_SUPPORTED_ALGORITHMS = frozenset({"rtn", "gptq", "awq", "fp8", "smoothquant"})

_EXTRA_KEYS_BY_ALGO: dict[str, tuple[str, ...]] = {
    "gptq": ("dampening_frac", "actorder", "block_size", "sequential_targets"),
    "awq": ("duo_scaling", "mappings", "sequential_targets"),
    "smoothquant": ("smoothing_strength", "mappings", "ignore"),
    "rtn": ("sequential_targets",),
    "fp8": ("sequential_targets",),
}


def _import_llmcompressor() -> dict[str, Any]:
    """Lazy-import llm-compressor module-level modifiers without ever touching oneshot()."""
    try:
        importlib.import_module("llmcompressor")
        quant_mod = importlib.import_module("llmcompressor.modifiers.quantization")
    except ImportError as exc:
        raise ImportError(
            "llmcompressor is required for LLMCompressorBackend. "
            "Install it with: pip install 'quantools[llmcompressor]' (or `pip install llmcompressor`)."
        ) from exc

    def _optional_attr(mod_name: str, attr_name: str, fallback: Any = None) -> Any:
        try:
            mod = importlib.import_module(mod_name)
            return getattr(mod, attr_name, fallback)
        except ImportError:
            return fallback

    quant_cls = getattr(quant_mod, "QuantizationModifier")
    gptq_cls = getattr(quant_mod, "GPTQModifier", quant_cls)
    awq_cls = _optional_attr("llmcompressor.modifiers.awq", "AWQModifier", None) or getattr(
        quant_mod, "AWQModifier", quant_cls
    )
    sq_cls = _optional_attr("llmcompressor.modifiers.smoothquant", "SmoothQuantModifier", None) or getattr(
        quant_mod, "SmoothQuantModifier", quant_cls
    )
    return {
        "rtn": quant_cls,
        "fp8": quant_cls,
        "gptq": gptq_cls,
        "awq": awq_cls,
        "smoothquant": sq_cls,
    }


class _SingleLinearWrapper(nn.Module):
    """Minimal per-module wrapper so llm-compressor modifiers run strictly at unit/module scope."""

    def __init__(self, mod_name: str, weight: torch.Tensor) -> None:
        super().__init__()
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        work_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        linear = nn.Linear(in_f, out_f, bias=False, device=weight.device, dtype=work_dtype)
        with torch.no_grad():
            linear.weight.copy_(weight.to(dtype=work_dtype))
        # Bookkeeping attribute kept on the wrapper (never passed to Pydantic modifier kwargs).
        self.module_name = mod_name
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.to(device=self.linear.weight.device, dtype=self.linear.weight.dtype))


def _build_lc_config_group(scheme: QuantScheme) -> dict[str, Any]:
    weights_cfg: dict[str, Any] = {
        "num_bits": scheme.w_bits,
        "type": scheme.w_type,
        "symmetric": scheme.w_symmetric,
        "strategy": scheme.w_strategy,
        "dynamic": False,
    }
    if scheme.w_strategy == "group":
        weights_cfg["group_size"] = scheme.group_size if scheme.group_size is not None else 128

    group: dict[str, Any] = {
        "targets": ["Linear"],
        "weights": weights_cfg,
    }
    if scheme.a_bits is not None:
        group["input_activations"] = {
            "num_bits": scheme.a_bits,
            "type": scheme.a_type or "int",
            "symmetric": scheme.a_symmetric,
            "strategy": scheme.a_strategy,
            "dynamic": scheme.a_dynamic,
        }
    return {"group_0": group}


def _build_modifier_kwargs(algo: str, scheme: QuantScheme) -> dict[str, Any]:
    """Build upstream llm-compressor-aligned modifier kwargs (no QuanTools-internal extra fields)."""
    if algo == "smoothquant":
        kwargs: dict[str, Any] = {
            "smoothing_strength": float(scheme.extra.get("smoothing_strength", 0.5)),
        }
        for key in _EXTRA_KEYS_BY_ALGO["smoothquant"]:
            if key in scheme.extra and key not in kwargs:
                kwargs[key] = scheme.extra[key]
        return kwargs

    kwargs = {
        "targets": ["Linear"],
        "config_groups": _build_lc_config_group(scheme),
    }
    for key in _EXTRA_KEYS_BY_ALGO.get(algo, ()):
        if key in scheme.extra:
            kwargs[key] = scheme.extra[key]
    return kwargs


def _run_modifier_on_module(modifier: Any, wrapper: _SingleLinearWrapper, act_x: torch.Tensor | None) -> None:
    if hasattr(modifier, "quantize_module"):
        modifier.quantize_module(wrapper, act_x)
        return

    state = type("_CalibState", (), {"model": wrapper, "data": act_x})()
    if hasattr(modifier, "on_initialize"):
        modifier.on_initialize(state)
    if hasattr(modifier, "on_start"):
        modifier.on_start(state)
    if act_x is not None and act_x.numel() > 0:
        with torch.no_grad():
            wrapper(act_x)
    if hasattr(modifier, "on_end"):
        modifier.on_end(state)
    if hasattr(modifier, "on_finalize"):
        modifier.on_finalize(state)


class LLMCompressorBackend:
    """Per-unit adapter invoking llm-compressor module modifiers (never whole-model oneshot())."""

    name: str = "llm_compressor"

    def quantize_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult:
        modifier_map = _import_llmcompressor()
        primary_cfg = _extract_primary_unit_cfg(unit_cfg, unit.name)
        head_dim: int | None = kwargs.get("head_dim")
        num_kv_heads: int | None = kwargs.get("num_kv_heads")
        is_mla: bool = bool(kwargs.get("is_mla", False))

        work_weights, online_transforms, fused_records = maybe_apply_unit_rotation(
            unit, weights, calib_inputs, primary_cfg.transform, head_dim=head_dim
        )
        unit_weights = kwargs.get("unit_weights") or work_weights
        eff_online = online_transforms or list(kwargs.get("unit_online_transforms") or ())
        precomputed_ctx: dict[str, Any] = {}

        out_tensors: dict[str, torch.Tensor] = {}
        module_configs: list[tuple[str, ResolvedModuleConfig]] = []
        warnings: list[str] = []
        warned_dead_experts: set[int] = set()
        resolved_ignore_mode: str | None = None
        target_device = dist_ctx.device if dist_ctx is not None else torch.device("cpu")

        for key, tensor in work_weights.items():
            cfg = resolve_module_cfg(unit_cfg, key, unit.name) if (key.endswith(".weight") and tensor.ndim == 2) else None
            if cfg is not None and cfg.scheme.ignore and resolved_ignore_mode is None:
                resolved_ignore_mode = cfg.ignore_mode
            if handle_ignored_or_aux_tensor(key, tensor, cfg, out_tensors, module_configs):
                continue

            assert cfg is not None
            algo = cfg.scheme.algorithm.lower()
            if algo not in _SUPPORTED_ALGORITHMS:
                raise ValueError(
                    f"Unsupported llm_compressor algorithm {cfg.scheme.algorithm!r}; "
                    f"expected one of {sorted(_SUPPORTED_ALGORITHMS)}"
                )

            stem = key[: -len(".weight")]
            module_configs.append((stem, cfg))
            expert_id = extract_expert_id(key)
            _, is_dead = slice_expert_activations(calib_inputs, expert_id)
            act_x = resolve_backend_calibration_input(
                key, calib_inputs, unit_weights, eff_online, unit.name, expert_id, is_dead, kwargs, precomputed_ctx
            )
            if act_x is not None and int(act_x.shape[-1]) != int(tensor.shape[1]):
                act_x = None

            needs_calib = algo in ("gptq", "awq", "smoothquant")
            empty_calib = act_x is None or act_x.numel() == 0
            if is_dead or (needs_calib and empty_calib):
                if not is_dead and needs_calib and empty_calib and expert_id is None:
                    warnings.append(
                        f"Module {stem!r} in unit {unit.name!r} received empty calibration inputs for {algo}; "
                        "falling back to weight-only RTN."
                    )
                quantize_weight_rtn(
                    key=key,
                    weight=tensor,
                    cfg=cfg,
                    act_tensor=act_x,
                    is_dead_expert=is_dead,
                    expert_id=expert_id,
                    unit_name=unit.name,
                    out_tensors=out_tensors,
                    warnings=warnings,
                    warned_dead_experts=warned_dead_experts,
                )
                continue

            wrapper = _SingleLinearWrapper(stem, tensor.to(device=target_device))
            mod_cls = modifier_map[algo]
            modifier = mod_cls(**_build_modifier_kwargs(algo, cfg.scheme))
            _run_modifier_on_module(modifier, wrapper, act_x.to(device=target_device) if act_x is not None else None)

            mod_buffers = dict(wrapper.linear.named_buffers())
            mod_params = dict(wrapper.linear.named_parameters())
            has_packed = "weight_scale" in mod_buffers or "weight_scale" in mod_params
            if has_packed:
                for sub_name, sub_tensor in {**mod_params, **mod_buffers}.items():
                    out_tensors[f"{stem}.{sub_name}"] = sub_tensor.detach().clone()
                if (
                    cfg.scheme.a_bits is not None
                    and not cfg.scheme.a_dynamic
                    and f"{stem}.input_scale" not in out_tensors
                ):
                    in_scale, in_zp = calibrate_activation_scale(act_x, cfg.scheme)
                    out_tensors[f"{stem}.input_scale"] = in_scale
                    if in_zp is not None:
                        out_tensors[f"{stem}.input_zero_point"] = in_zp
            else:
                updated_w = wrapper.linear.weight.detach()
                quantize_weight_rtn(
                    key=key,
                    weight=updated_w,
                    cfg=cfg,
                    act_tensor=act_x,
                    is_dead_expert=False,
                    expert_id=expert_id,
                    unit_name=unit.name,
                    out_tensors=out_tensors,
                    warnings=warnings,
                    warned_dead_experts=warned_dead_experts,
                )

        kv_tensors, kv_scheme, kv_warnings = maybe_calibrate_kv_cache(
            unit,
            work_weights,
            calib_inputs,
            primary_cfg.kv_cache,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            is_mla=is_mla,
            kv_lora_rank=kwargs.get("kv_lora_rank"),
            qk_rope_head_dim=kwargs.get("qk_rope_head_dim"),
        )
        out_tensors.update(kv_tensors)
        warnings.extend(kv_warnings)

        return QuantizedUnitResult(
            unit_name=unit.name,
            tensors=out_tensors,
            config_groups=build_config_groups(unit.name, module_configs, self.name),
            kv_scheme=kv_scheme,
            online_transforms=online_transforms,
            fused_records=fused_records,
            warnings=warnings,
            ignore_mode=resolved_ignore_mode,
        )
