from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from quantools.schema.recipe import KVCacheConfig, QuantScheme, ResolvedModuleConfig, TransformConfig
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult
from quantools.transforms.kv_cache import KVCacheCalibrator
from quantools.transforms.rotation import apply_unit_rotation

_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")

_FP8_SPECS: dict[str, tuple[torch.dtype, float]] = {
    "fp8_e4m3": (torch.float8_e4m3fn, 448.0),
    "fp8_e5m2": (torch.float8_e5m2, 57344.0),
}

_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def _quantize_chunk(
    vals: torch.Tensor,
    bits: int,
    qtype: str,
    float_dtype: str | None,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize a 2D [rows, elems] float32 chunk returning (q, scale, zp, dequant_f32)."""
    if qtype == "float":
        if bits == 8:
            spec_name = float_dtype or "fp8_e4m3"
            if spec_name not in _FP8_SPECS:
                raise ValueError(f"Unsupported FP8 dtype: {spec_name!r}")
            fp_dtype, fp_max = _FP8_SPECS[spec_name]
            amax = vals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = amax / fp_max
            q = (vals / scale).clamp(-fp_max, fp_max).to(fp_dtype)
            deq = q.to(torch.float32) * scale
            return q, scale, None, deq

        if bits == 4:
            spec_name = float_dtype or "fp4_e2m1"
            if spec_name != "fp4_e2m1":
                raise ValueError(f"Unsupported 4-bit float dtype: {spec_name!r}")
            amax = vals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            scale = amax / 6.0
            normed = vals / scale
            sign = (normed < 0).to(torch.uint8)
            pos_lut = _E2M1_POS.to(device=vals.device)
            mag_idx = (normed.abs().unsqueeze(-1) - pos_lut).abs().argmin(dim=-1).to(torch.uint8)
            sign = torch.where(mag_idx == 0, torch.zeros_like(sign), sign)
            codes = (sign << 3) | mag_idx
            deq = _E2M1_LUT.to(device=vals.device)[codes.to(torch.long)] * scale
            return codes, scale, None, deq

        raise ValueError(f"Unsupported float quantization bitwidth: bits={bits}")

    if not (2 <= bits <= 8):
        raise ValueError(f"Integer quantization bits must be in [2, 8], got {bits}")

    if symmetric:
        qmax = float((1 << (bits - 1)) - 1)
        amax = vals.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = amax / qmax
        q = torch.round(vals / scale).clamp(-qmax, qmax).to(torch.int8)
        deq = q.to(torch.float32) * scale
        return q, scale, None, deq

    qmax_u = float((1 << bits) - 1)
    v_min = vals.amin(dim=-1, keepdim=True)
    v_max = vals.amax(dim=-1, keepdim=True)
    zeros = torch.zeros_like(v_min)
    r_min = torch.minimum(v_min, zeros)
    r_max = torch.maximum(v_max, zeros)
    scale = (r_max - r_min).clamp(min=1e-12) / qmax_u
    zp = torch.round(-r_min / scale).clamp(0.0, qmax_u).to(torch.int32)
    q_int = (torch.round(vals / scale) + zp.to(torch.float32)).clamp(0.0, qmax_u)
    q_store = q_int.to(torch.int8 if bits <= 4 else torch.uint8)
    deq = (q_int - zp.to(torch.float32)) * scale
    return q_store, scale, zp, deq


def _quantize_grouped_2d(
    x_2d: torch.Tensor,
    group_size: int,
    bits: int,
    qtype: str,
    float_dtype: str | None,
    symmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize [rows, cols] along dim=-1 in chunks of group_size without tail padding bias."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    rows, cols = x_2d.shape
    n_full = cols // group_size
    rem = cols % group_size

    q_parts: list[torch.Tensor] = []
    s_parts: list[torch.Tensor] = []
    z_parts: list[torch.Tensor] = []
    deq_parts: list[torch.Tensor] = []

    if n_full > 0:
        main = x_2d[:, : n_full * group_size].reshape(rows * n_full, group_size)
        q_m, s_m, z_m, d_m = _quantize_chunk(main, bits, qtype, float_dtype, symmetric)
        q_parts.append(q_m.reshape(rows, n_full * group_size))
        s_parts.append(s_m.reshape(rows, n_full))
        if z_m is not None:
            z_parts.append(z_m.reshape(rows, n_full))
        deq_parts.append(d_m.reshape(rows, n_full * group_size))

    if rem > 0:
        tail = x_2d[:, n_full * group_size :]
        q_t, s_t, z_t, d_t = _quantize_chunk(tail, bits, qtype, float_dtype, symmetric)
        q_parts.append(q_t)
        s_parts.append(s_t)
        if z_t is not None:
            z_parts.append(z_t)
        deq_parts.append(d_t)

    q_out = q_parts[0] if len(q_parts) == 1 else torch.cat(q_parts, dim=-1)
    s_out = s_parts[0] if len(s_parts) == 1 else torch.cat(s_parts, dim=-1)
    z_out = (z_parts[0] if len(z_parts) == 1 else torch.cat(z_parts, dim=-1)) if z_parts else None
    deq_out = deq_parts[0] if len(deq_parts) == 1 else torch.cat(deq_parts, dim=-1)
    return q_out, s_out, z_out, deq_out


def _resolve_params(scheme: QuantScheme, is_activation: bool) -> tuple[int, str, str | None, bool, str, int | None]:
    if not is_activation:
        return (
            scheme.w_bits,
            scheme.w_type,
            scheme.w_float_dtype,
            scheme.w_symmetric,
            scheme.w_strategy,
            scheme.group_size,
        )
    assert scheme.a_bits is not None
    a_type = scheme.a_type or "int"
    a_float = scheme.extra.get("a_float_dtype")
    if a_type == "float" and a_float is None:
        a_float = "fp8_e4m3" if scheme.a_bits == 8 else "fp4_e2m1"
    return (
        scheme.a_bits,
        a_type,
        a_float,
        scheme.a_symmetric,
        scheme.a_strategy,
        None,
    )


def quantize_tensor_with_params(
    x: torch.Tensor,
    bits: int,
    qtype: str,
    float_dtype: str | None,
    symmetric: bool,
    strategy: str,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Quantize a tensor in SM80-safe FP32 math, returning (q, scale, zero_point, dequant)."""
    if x.numel() == 0:
        empty_scale = torch.ones((1,), device=x.device, dtype=torch.float32)
        return x.clone(), empty_scale, None, x.clone()

    x_f32 = x.detach().to(torch.float32)

    if strategy == "tensor" or x_f32.ndim < 2:
        q_flat, s_flat, z_flat, d_flat = _quantize_chunk(
            x_f32.reshape(1, -1), bits, qtype, float_dtype, symmetric
        )
        return (
            q_flat.reshape(x.shape),
            s_flat.reshape(1),
            z_flat.reshape(1) if z_flat is not None else None,
            d_flat.reshape(x.shape).to(dtype=x.dtype),
        )

    if strategy == "channel":
        rows = x_f32.shape[0]
        q_2d, s_2d, z_2d, d_2d = _quantize_chunk(
            x_f32.reshape(rows, -1), bits, qtype, float_dtype, symmetric
        )
        return (
            q_2d.reshape(x.shape),
            s_2d.reshape(rows, 1),
            z_2d.reshape(rows, 1) if z_2d is not None else None,
            d_2d.reshape(x.shape).to(dtype=x.dtype),
        )

    if strategy == "token":
        cols = x_f32.shape[-1]
        q_2d, s_2d, z_2d, d_2d = _quantize_chunk(
            x_f32.reshape(-1, cols), bits, qtype, float_dtype, symmetric
        )
        s_shape = (*x.shape[:-1], 1)
        return (
            q_2d.reshape(x.shape),
            s_2d.reshape(s_shape),
            z_2d.reshape(s_shape) if z_2d is not None else None,
            d_2d.reshape(x.shape).to(dtype=x.dtype),
        )

    if strategy == "group":
        gs = group_size if group_size is not None else 128
        cols = x_f32.shape[-1]
        rows = math.prod(x_f32.shape[:-1])
        q_2d, s_2d, z_2d, d_2d = _quantize_grouped_2d(
            x_f32.reshape(rows, cols), gs, bits, qtype, float_dtype, symmetric
        )
        s_shape = (*x.shape[:-1], s_2d.shape[-1])
        return (
            q_2d.reshape(x.shape),
            s_2d.reshape(s_shape),
            z_2d.reshape(s_shape) if z_2d is not None else None,
            d_2d.reshape(x.shape).to(dtype=x.dtype),
        )

    raise ValueError(f"Unsupported quantization strategy: {strategy!r}")


def fake_quantize_tensor(
    x: torch.Tensor,
    scheme: QuantScheme,
    *,
    is_activation: bool = False,
) -> torch.Tensor:
    """SM80-safe fake quantization for weights or activations; single source of truth for diagnostics."""
    if scheme.ignore or x.numel() == 0:
        return x.clone()
    if is_activation and scheme.a_bits is None:
        return x.clone()

    bits, qtype, float_dtype, symmetric, strategy, group_size = _resolve_params(scheme, is_activation)
    _, _, _, dequant = quantize_tensor_with_params(
        x,
        bits=bits,
        qtype=qtype,
        float_dtype=float_dtype,
        symmetric=symmetric,
        strategy=strategy,
        group_size=group_size,
    )
    return dequant


def quantize_linear_weight(
    w: torch.Tensor,
    scheme: QuantScheme,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize a linear weight tensor into (q_weight, weight_scale, weight_zero_point)."""
    q_w, scale, zp, _ = quantize_tensor_with_params(
        w,
        bits=scheme.w_bits,
        qtype=scheme.w_type,
        float_dtype=scheme.w_float_dtype,
        symmetric=scheme.w_symmetric,
        strategy=scheme.w_strategy,
        group_size=scheme.group_size,
    )
    return q_w, scale, zp


def calibrate_activation_scale(
    x: torch.Tensor | None,
    scheme: QuantScheme,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Calibrate static activation input_scale (and optional input_zero_point) on SM80 FP32."""
    if scheme.a_bits is None:
        raise ValueError("Cannot calibrate activation scale when scheme.a_bits is None")
    if x is None or x.numel() == 0:
        return torch.ones((1,), dtype=torch.float32), None

    bits, qtype, float_dtype, symmetric, strategy, group_size = _resolve_params(scheme, is_activation=True)
    # Static activation scales use per-tensor statistics unless explicitly token-shaped.
    eff_strategy = "tensor" if strategy == "token" else strategy
    _, scale, zp, _ = quantize_tensor_with_params(
        x,
        bits=bits,
        qtype=qtype,
        float_dtype=float_dtype,
        symmetric=symmetric,
        strategy=eff_strategy,
        group_size=group_size,
    )
    return scale, zp


def resolve_module_cfg(
    unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
    key: str,
    unit_name: str,
) -> ResolvedModuleConfig:
    """Resolve the effective ResolvedModuleConfig for a tensor key within a LayerUnit."""
    if isinstance(unit_cfg, ResolvedModuleConfig):
        return unit_cfg
    mod_name = key[: -len(".weight")] if key.endswith(".weight") else key
    for candidate in (key, mod_name, unit_name, "default"):
        if candidate in unit_cfg:
            return unit_cfg[candidate]
    if len(unit_cfg) == 1:
        return next(iter(unit_cfg.values()))
    raise KeyError(f"No ResolvedModuleConfig found for {key!r} in unit {unit_name!r}")


def scheme_format_name(scheme: QuantScheme) -> str:
    """Map a QuantScheme to its compressed-tensors >= 0.9 group format."""
    if scheme.ignore:
        return "dense"
    if scheme.w_type == "float" and scheme.w_bits == 8:
        return "float-quantized"
    if scheme.w_bits <= 4:
        return "pack-quantized"
    return "int-quantized"


def _module_config_signature(cfg: ResolvedModuleConfig, backend_name: str) -> tuple[Any, ...]:
    s = cfg.scheme
    return (
        backend_name,
        s.algorithm,
        s.ignore,
        cfg.ignore_mode if s.ignore else None,
        s.w_bits,
        s.w_type,
        s.w_float_dtype,
        s.w_symmetric,
        s.w_strategy,
        s.group_size if s.w_strategy == "group" else None,
        s.a_bits,
        s.a_type,
        s.a_symmetric,
        s.a_dynamic,
        s.a_strategy,
    )


def build_config_groups(
    unit_name: str,
    module_configs: list[tuple[str, ResolvedModuleConfig]],
    backend_name: str,
) -> list[dict[str, Any]]:
    """Group quantized/ignored modules with identical configs into non-overlapping config_groups."""
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for mod_name, cfg in module_configs:
        sig = _module_config_signature(cfg, backend_name)
        if sig not in grouped:
            s = cfg.scheme
            act_dict: dict[str, Any] | None = None
            if not s.ignore and s.a_bits is not None:
                a_type = s.a_type or "int"
                act_dict = {
                    "num_bits": s.a_bits,
                    "type": a_type,
                    "float_dtype": s.extra.get("a_float_dtype")
                    or (("fp8_e4m3" if s.a_bits == 8 else "fp4_e2m1") if a_type == "float" else None),
                    "symmetric": s.a_symmetric,
                    "dynamic": s.a_dynamic,
                    "strategy": s.a_strategy,
                }
            idx = len(grouped)
            grouped[sig] = {
                "group_name": f"{unit_name}:group_{idx}",
                "targets": [],
                "format": scheme_format_name(s),
                "weights": {
                    "num_bits": s.w_bits,
                    "type": s.w_type,
                    "float_dtype": s.w_float_dtype,
                    "symmetric": s.w_symmetric,
                    "strategy": s.w_strategy,
                    "group_size": s.group_size if s.w_strategy == "group" else None,
                    "dynamic": False,
                    "ignore": s.ignore,
                },
                "input_activations": act_dict,
                "algorithm": s.algorithm,
                "backend": backend_name,
                "ignore_mode": cfg.ignore_mode if s.ignore else None,
            }
        if mod_name not in grouped[sig]["targets"]:
            grouped[sig]["targets"].append(mod_name)
    return list(grouped.values())


def extract_expert_id(key: str) -> int | None:
    """Return routed MoE expert index from a weight key, or None if not a routed expert tensor."""
    match = _EXPERT_RE.search(key)
    return int(match.group(1)) if match is not None else None


def slice_expert_activations(
    calib_inputs: ActivationBatch | None,
    expert_id: int | None,
) -> tuple[torch.Tensor | None, bool]:
    """Return (activation_tensor_or_None, is_dead_zero_token_expert)."""
    if calib_inputs is None:
        return None, False
    hidden = calib_inputs.hidden_states
    if hidden.numel() == 0:
        return hidden.reshape(0, hidden.shape[-1] if hidden.ndim >= 1 else 0), expert_id is not None

    flat = hidden.reshape(-1, hidden.shape[-1])
    if expert_id is None or calib_inputs.router_indices is None:
        return flat, False

    if expert_id not in calib_inputs.router_indices:
        return flat[:0], True

    idx = calib_inputs.router_indices[expert_id]
    if idx.numel() == 0:
        return flat[:0], True
    if idx.dtype == torch.bool:
        selected = flat[idx.reshape(-1)]
    else:
        selected = flat[idx.reshape(-1).long()]
    return selected, selected.shape[0] == 0


def compute_module_calibration_input(
    key: str,
    base_x: torch.Tensor | None,
    weights: dict[str, torch.Tensor],
) -> torch.Tensor | None:
    """Compute effective input activation for a submodule (handles MLP down_proj intermediate dims)."""
    if base_x is None or base_x.numel() == 0:
        return base_x
    w = weights.get(key)
    if w is None or w.ndim != 2:
        return base_x
    in_dim = int(w.shape[1])
    if base_x.shape[-1] == in_dim:
        return base_x

    if key.endswith("down_proj.weight"):
        prefix = key[: -len("down_proj.weight")]
        gate_w = weights.get(f"{prefix}gate_proj.weight")
        up_w = weights.get(f"{prefix}up_proj.weight")
        x_f32 = base_x.reshape(-1, base_x.shape[-1]).to(torch.float32)
        if gate_w is not None and up_w is not None and gate_w.shape[1] == x_f32.shape[-1]:
            g = x_f32 @ gate_w.to(device=x_f32.device, dtype=torch.float32).T
            u = x_f32 @ up_w.to(device=x_f32.device, dtype=torch.float32).T
            return (F.silu(g) * u).to(dtype=base_x.dtype)
        if gate_w is not None and gate_w.shape[1] == x_f32.shape[-1]:
            return F.silu(x_f32 @ gate_w.to(device=x_f32.device, dtype=torch.float32).T).to(dtype=base_x.dtype)
    return base_x


def maybe_apply_unit_rotation(
    unit: LayerUnit,
    weights: dict[str, torch.Tensor],
    calib_inputs: ActivationBatch | None,
    transform_cfg: TransformConfig | None,
    head_dim: int | None = None,
) -> tuple[dict[str, torch.Tensor], list[dict], list[dict]]:
    """Apply unit rotation if configured, returning (rotated_weights, online_transforms, fused_records)."""
    if transform_cfg is None:
        return dict(weights), [], []
    calib_tensor = calib_inputs.hidden_states if calib_inputs is not None else None
    rot = apply_unit_rotation(unit, weights, calib_tensor, transform_cfg, head_dim=head_dim)
    return rot.weights, rot.online_transforms, rot.fused_records


def maybe_calibrate_kv_cache(
    unit: LayerUnit,
    weights: dict[str, torch.Tensor],
    calib_inputs: ActivationBatch | None,
    kv_cfg: KVCacheConfig | None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    is_mla: bool = False,
) -> tuple[dict[str, torch.Tensor], dict | None, list[str]]:
    """Calibrate KV cache scales on decoder attention projections when KVCacheConfig is set."""
    if kv_cfg is None or unit.kind != "decoder":
        return {}, None, []

    k_key = next((k for k in weights if k.endswith("k_proj.weight") and weights[k].ndim == 2), None)
    v_key = next((k for k in weights if k.endswith("v_proj.weight") and weights[k].ndim == 2), None)
    mla_key = next((k for k in weights if k.endswith("kv_a_proj_with_mqa.weight") and weights[k].ndim == 2), None)

    if k_key is None and mla_key is None:
        return {}, None, []

    if is_mla or mla_key is not None:
        ref_key = mla_key or k_key
        assert ref_key is not None
        attn_prefix = ref_key.rsplit(".", 2)[0]
        eff_heads = num_kv_heads or 1
        eff_head_dim = head_dim or int(weights[ref_key].shape[0])
        calibrator = KVCacheCalibrator(kv_cfg, eff_heads, eff_head_dim, is_mla=True)
        if not calibrator.is_dynamic:
            if calib_inputs is None or calib_inputs.hidden_states.numel() == 0:
                return {}, None, [
                    f"Skipping static KV cache calibration for {unit.name!r}: empty calibration activations."
                ]
            x_f32 = calib_inputs.hidden_states.to(torch.float32)
            w_mla = weights[ref_key].to(device=x_f32.device, dtype=torch.float32)
            kv_latent = x_f32 @ w_mla.T
            calibrator.observe(kv_latent)
        kv_res = calibrator.finalize(attn_prefix)
        return {**kv_res.scales, **kv_res.zero_points}, kv_res.scheme_meta, []

    assert k_key is not None
    attn_prefix = k_key.rsplit(".", 2)[0]
    kv_dim = int(weights[k_key].shape[0])
    if num_kv_heads is not None and head_dim is not None:
        eff_heads, eff_head_dim = num_kv_heads, head_dim
    elif head_dim is not None and kv_dim % head_dim == 0:
        eff_heads, eff_head_dim = kv_dim // head_dim, head_dim
    elif num_kv_heads is not None and kv_dim % num_kv_heads == 0:
        eff_heads, eff_head_dim = num_kv_heads, kv_dim // num_kv_heads
    else:
        eff_head_dim = 32 if kv_dim % 32 == 0 else kv_dim
        eff_heads = kv_dim // eff_head_dim

    calibrator = KVCacheCalibrator(kv_cfg, eff_heads, eff_head_dim, is_mla=False)
    if not calibrator.is_dynamic:
        if calib_inputs is None or calib_inputs.hidden_states.numel() == 0:
            return {}, None, [
                f"Skipping static KV cache calibration for {unit.name!r}: empty calibration activations."
            ]
        x_f32 = calib_inputs.hidden_states.to(torch.float32)
        k_act = x_f32 @ weights[k_key].to(device=x_f32.device, dtype=torch.float32).T
        v_act = (
            x_f32 @ weights[v_key].to(device=x_f32.device, dtype=torch.float32).T
            if v_key is not None
            else None
        )
        calibrator.observe(k_act, v_act)
    kv_res = calibrator.finalize(attn_prefix)
    return {**kv_res.scales, **kv_res.zero_points}, kv_res.scheme_meta, []


def _extract_primary_unit_cfg(
    unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
    unit_name: str,
) -> ResolvedModuleConfig:
    if isinstance(unit_cfg, ResolvedModuleConfig):
        return unit_cfg
    for candidate in (unit_name, "default"):
        if candidate in unit_cfg:
            return unit_cfg[candidate]
    return next(iter(unit_cfg.values()))


def quantize_weight_rtn(
    key: str,
    weight: torch.Tensor,
    cfg: ResolvedModuleConfig,
    act_tensor: torch.Tensor | None,
    is_dead_expert: bool,
    expert_id: int | None,
    unit_name: str,
    out_tensors: dict[str, torch.Tensor],
    warnings: list[str],
    warned_dead_experts: set[int],
) -> None:
    """Quantize one linear weight with RTN (weight + optional static input scale) into out_tensors."""
    stem = key[: -len(".weight")]
    q_w, w_scale, w_zp = quantize_linear_weight(weight, cfg.scheme)
    out_tensors[key] = q_w
    out_tensors[f"{stem}.weight_scale"] = w_scale
    if w_zp is not None:
        out_tensors[f"{stem}.weight_zero_point"] = w_zp

    if cfg.scheme.a_bits is not None and not cfg.scheme.a_dynamic:
        if is_dead_expert or act_tensor is None or act_tensor.numel() == 0:
            if expert_id is not None and expert_id not in warned_dead_experts:
                warned_dead_experts.add(expert_id)
                warnings.append(
                    f"MoE expert {expert_id} in unit {unit_name!r} received 0 calibration tokens; "
                    "falling back to weight-only RTN."
                )
            elif expert_id is None:
                warnings.append(
                    f"Module {stem!r} in unit {unit_name!r} received empty calibration activations; "
                    "falling back to weight-only RTN."
                )
            return
        in_scale, in_zp = calibrate_activation_scale(act_tensor, cfg.scheme)
        out_tensors[f"{stem}.input_scale"] = in_scale
        if in_zp is not None:
            out_tensors[f"{stem}.input_zero_point"] = in_zp
    elif is_dead_expert and expert_id is not None and expert_id not in warned_dead_experts:
        warned_dead_experts.add(expert_id)
        warnings.append(
            f"MoE expert {expert_id} in unit {unit_name!r} received 0 calibration tokens; "
            "falling back to weight-only RTN."
        )


def handle_ignored_or_aux_tensor(
    key: str,
    tensor: torch.Tensor,
    cfg: ResolvedModuleConfig | None,
    out_tensors: dict[str, torch.Tensor],
    module_configs: list[tuple[str, ResolvedModuleConfig]],
) -> bool:
    """Handle non-linear tensors and ignored linear weights. Returns True if handled."""
    if not (key.endswith(".weight") and tensor.ndim == 2):
        out_tensors[key] = tensor.clone()
        return True
    if cfg is not None and cfg.scheme.ignore:
        stem = key[: -len(".weight")]
        out_tensors[key] = tensor.to(torch.bfloat16) if cfg.ignore_mode == "upcast_bf16" else tensor.clone()
        module_configs.append((stem, cfg))
        return True
    return False


class NativeRTNBackend:
    """SM80-safe pure PyTorch RTN quantization backend (W4A16, W4A8, W8A8, FP8, W4A4)."""

    name: str = "native_rtn"

    def quantize_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult:
        del dist_ctx
        primary_cfg = _extract_primary_unit_cfg(unit_cfg, unit.name)
        head_dim: int | None = kwargs.get("head_dim")
        num_kv_heads: int | None = kwargs.get("num_kv_heads")
        is_mla: bool = bool(kwargs.get("is_mla", False))

        work_weights, online_transforms, fused_records = maybe_apply_unit_rotation(
            unit, weights, calib_inputs, primary_cfg.transform, head_dim=head_dim
        )

        out_tensors: dict[str, torch.Tensor] = {}
        module_configs: list[tuple[str, ResolvedModuleConfig]] = []
        warnings: list[str] = []
        warned_dead_experts: set[int] = set()
        resolved_ignore_mode: str | None = None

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
            base_x, is_dead = slice_expert_activations(calib_inputs, expert_id)
            act_x = None if is_dead else compute_module_calibration_input(key, base_x, work_weights)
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

        kv_tensors, kv_scheme, kv_warnings = maybe_calibrate_kv_cache(
            unit,
            work_weights,
            calib_inputs,
            primary_cfg.kv_cache,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            is_mla=is_mla,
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
