from __future__ import annotations

import importlib
import inspect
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


def _import_auto_round() -> Any:
    """Lazy-import AutoRound so core QuanTools runs without auto-round installed."""
    try:
        mod = importlib.import_module("auto_round")
        return getattr(mod, "AutoRound")
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "auto_round is required for AutoRoundBackend. "
            "Install it with: pip install 'quantools[autoround]' (or `pip install auto-round`)."
        ) from exc


class _UnitModuleWrapper(nn.Module):
    """Per-unit nn.Module container exposing active linear projections with original relative paths."""

    def __init__(self) -> None:
        super().__init__()
        self._key_to_mod: dict[str, nn.Linear] = {}
        self._per_mod_inputs: dict[str, torch.Tensor] = {}

    def add_linear(
        self,
        full_key: str,
        rel_mod_path: str,
        weight: torch.Tensor,
        calib_x: torch.Tensor,
    ) -> None:
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        work_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        linear = nn.Linear(in_f, out_f, bias=False, device=weight.device, dtype=work_dtype)
        with torch.no_grad():
            linear.weight.copy_(weight.to(dtype=work_dtype))

        parts = rel_mod_path.split(".")
        curr: nn.Module = self
        for part in parts[:-1]:
            if part not in curr._modules:
                curr.add_module(part, nn.Module())
            nxt = curr._modules[part]
            assert nxt is not None
            curr = nxt
        curr.add_module(parts[-1], linear)
        self._key_to_mod[full_key] = linear
        self._per_mod_inputs[full_key] = calib_x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for key, mod in self._key_to_mod.items():
            if key in self._per_mod_inputs and self._per_mod_inputs[key].shape[-1] == mod.in_features:
                act = self._per_mod_inputs[key]
            elif x.shape[-1] == mod.in_features:
                act = x
            else:
                continue
            y = mod(act.to(device=mod.weight.device, dtype=mod.weight.dtype))
            outs.append(y.reshape(-1, mod.out_features))
        if not outs:
            return x
        min_rows = min(o.shape[0] for o in outs)
        return torch.cat([o[:min_rows] for o in outs], dim=-1)


def _scheme_group_signature(scheme: QuantScheme) -> tuple[Any, ...]:
    return (
        scheme.w_bits,
        scheme.w_type,
        scheme.w_float_dtype,
        scheme.w_symmetric,
        scheme.w_strategy,
        scheme.group_size if scheme.w_strategy == "group" else None,
        scheme.a_bits,
        scheme.a_type,
        scheme.a_symmetric,
        scheme.a_dynamic,
        scheme.a_strategy,
        tuple(sorted((k, repr(v)) for k, v in scheme.extra.items())),
    )


def _build_autoround_kwargs(
    scheme: QuantScheme,
    auto_round_cls: Any,
    group_calib_x: torch.Tensor,
) -> dict[str, Any]:
    extra = scheme.extra
    kwargs: dict[str, Any] = {
        "bits": scheme.w_bits,
        "group_size": scheme.group_size if scheme.group_size is not None else 128,
        "sym": scheme.w_symmetric,
        "iters": int(extra.get("iters", 200)),
        "enable_minmax_tuning": bool(extra.get("enable_minmax_tuning", True)),
        "batch_size": int(extra.get("batch_size", 8)),
        "amp": bool(extra.get("amp", True)),
    }
    if "lr" in extra and extra["lr"] is not None:
        kwargs["lr"] = float(extra["lr"])
    if scheme.w_type == "float":
        kwargs["data_type"] = scheme.w_float_dtype or ("fp8_e4m3" if scheme.w_bits == 8 else "fp4")
    if scheme.a_bits is not None:
        kwargs["act_bits"] = scheme.a_bits
        kwargs["act_sym"] = scheme.a_symmetric
        kwargs["act_dynamic"] = scheme.a_dynamic
        if scheme.a_type == "float":
            kwargs["act_data_type"] = extra.get("a_float_dtype", "fp8_e4m3" if scheme.a_bits == 8 else "fp4")
    for k, v in extra.items():
        if k not in kwargs and k != "a_float_dtype":
            kwargs[k] = v

    try:
        sig = inspect.signature(auto_round_cls.__init__)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    if "dataloader" in params or has_var_kw:
        kwargs["dataloader"] = [group_calib_x]
    elif "calib_data" in params:
        kwargs["calib_data"] = group_calib_x

    return kwargs


class AutoRoundBackend:
    """Per-unit adapter invoking native auto_round block sign-gradient optimization."""

    name: str = "auto_round"

    def quantize_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult:
        auto_round_cls = _import_auto_round()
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

        grouped_entries: dict[
            tuple[Any, ...],
            list[tuple[str, torch.Tensor, ResolvedModuleConfig, torch.Tensor, int | None]],
        ] = {}
        prefix = f"{unit.name}."
        empty_global_calib = calib_inputs is None or calib_inputs.hidden_states.numel() == 0

        for key, tensor in work_weights.items():
            cfg = resolve_module_cfg(unit_cfg, key, unit.name) if (key.endswith(".weight") and tensor.ndim == 2) else None
            if cfg is not None and cfg.scheme.ignore and resolved_ignore_mode is None:
                resolved_ignore_mode = cfg.ignore_mode
            if handle_ignored_or_aux_tensor(key, tensor, cfg, out_tensors, module_configs):
                continue

            assert cfg is not None
            stem = key[: -len(".weight")]
            module_configs.append((stem, cfg))
            expert_id = extract_expert_id(key)
            _, is_dead = slice_expert_activations(calib_inputs, expert_id)
            act_x = resolve_backend_calibration_input(
                key, calib_inputs, unit_weights, eff_online, unit.name, expert_id, is_dead, kwargs, precomputed_ctx
            )
            if act_x is not None and int(act_x.shape[-1]) != int(tensor.shape[1]):
                act_x = None

            if is_dead or empty_global_calib or act_x is None or act_x.numel() == 0:
                if not is_dead and empty_global_calib and expert_id is None and not warnings:
                    warnings.append(
                        f"Unit {unit.name!r} received empty calibration inputs for auto_round; "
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

            sig = _scheme_group_signature(cfg.scheme)
            grouped_entries.setdefault(sig, []).append((key, tensor, cfg, act_x, expert_id))

        for entries in grouped_entries.values():
            wrapper = _UnitModuleWrapper()
            for key, tensor, _, act_x, _ in entries:
                stem = key[: -len(".weight")]
                rel_path = stem[len(prefix) :] if stem.startswith(prefix) else stem
                wrapper.add_linear(
                    key,
                    rel_path,
                    tensor.to(device=target_device),
                    act_x.to(device=target_device),
                )

            group_scheme = entries[0][2].scheme
            first_dim = int(entries[0][3].shape[-1])
            same_dim = all(int(e[3].shape[-1]) == first_dim for e in entries)
            if calib_inputs is not None and (not same_dim or int(calib_inputs.hidden_states.shape[-1]) == first_dim):
                group_calib_x = calib_inputs.hidden_states.to(device=target_device)
            else:
                group_calib_x = entries[0][3].to(device=target_device)
            ar_kwargs = _build_autoround_kwargs(group_scheme, auto_round_cls, group_calib_x)
            ar = auto_round_cls(wrapper, **ar_kwargs)
            ar_result = ar.quantize()
            q_model = ar_result[0] if isinstance(ar_result, tuple) else ar_result

            for key, orig_w, cfg, act_x, expert_id in entries:
                stem = key[: -len(".weight")]
                rel_path = stem[len(prefix) :] if stem.startswith(prefix) else stem
                sub_mod = wrapper._key_to_mod[key]
                if q_model is not None and q_model is not wrapper:
                    try:
                        sub_mod = q_model.get_submodule(rel_path)
                    except AttributeError:
                        pass

                mod_buffers = dict(sub_mod.named_buffers())
                mod_params = dict(sub_mod.named_parameters())
                if "weight_scale" in mod_buffers or "scales" in mod_buffers:
                    scale_tensor = mod_buffers.get("weight_scale")
                    if scale_tensor is None:
                        scale_tensor = mod_buffers["scales"]
                    out_tensors[key] = (
                        mod_buffers.get("qweight")
                        if "qweight" in mod_buffers
                        else mod_params.get("weight", orig_w)
                    ).detach().clone()
                    out_tensors[f"{stem}.weight_scale"] = scale_tensor.detach().clone()
                    zp_tensor = mod_buffers.get("weight_zero_point")
                    if zp_tensor is None:
                        zp_tensor = mod_buffers.get("zeros")
                    if zp_tensor is not None:
                        out_tensors[f"{stem}.weight_zero_point"] = zp_tensor.detach().clone()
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
                    tuned_w = sub_mod.weight.detach() if hasattr(sub_mod, "weight") else orig_w
                    quantize_weight_rtn(
                        key=key,
                        weight=tuned_w,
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
