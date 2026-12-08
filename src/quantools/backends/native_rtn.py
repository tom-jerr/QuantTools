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
from quantools.transforms.rotation import apply_online_transforms, apply_unit_rotation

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


def _apply_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.to(torch.float32)
    rms = x_f.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    normed = x_f * rms
    if weight is not None:
        normed = normed * weight.to(device=x_f.device, dtype=torch.float32)
    return normed


def apply_qk_norm_and_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    head_dim: int,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    rope_theta: float | None = None,
    rms_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional per-head QK-Norm (e.g., Qwen3) and NeoX RoPE in float32."""
    orig_q_shape = q.shape
    orig_k_shape = k.shape
    q_dim, k_dim = int(q.shape[-1]), int(k.shape[-1])
    if head_dim <= 0 or q_dim % head_dim != 0 or k_dim % head_dim != 0:
        return q, k

    q_4d = q.to(torch.float32).reshape(*q.shape[:-1], q_dim // head_dim, head_dim)
    k_4d = k.to(torch.float32).reshape(*k.shape[:-1], k_dim // head_dim, head_dim)

    if q_norm_w is not None and int(q_norm_w.numel()) == head_dim:
        q_4d = _apply_rmsnorm(q_4d, q_norm_w, eps=rms_norm_eps)
    if k_norm_w is not None and int(k_norm_w.numel()) == head_dim:
        k_4d = _apply_rmsnorm(k_4d, k_norm_w, eps=rms_norm_eps)

    if rope_theta is not None and rope_theta > 0 and head_dim % 2 == 0:
        seq_len = int(q_4d.shape[-3]) if q_4d.ndim >= 3 else 1
        inv_freq = 1.0 / (
            float(rope_theta)
            ** (torch.arange(0, head_dim, 2, device=q_4d.device, dtype=torch.float32) / float(head_dim))
        )
        pos = torch.arange(seq_len, device=q_4d.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(-2)  # (S, 1, D)
        sin = emb.sin().unsqueeze(-2)
        while cos.ndim < q_4d.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        def _rotate_half(t: torch.Tensor) -> torch.Tensor:
            half = t.shape[-1] // 2
            return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

        q_4d = q_4d * cos + _rotate_half(q_4d) * sin
        k_4d = k_4d * cos + _rotate_half(k_4d) * sin

    return q_4d.reshape(orig_q_shape), k_4d.reshape(orig_k_shape)


def _find_key_ending(weights: Mapping[str, torch.Tensor], suffixes: tuple[str, ...]) -> str | None:
    for suffix in suffixes:
        for key in weights:
            if key.endswith(suffix):
                return key
    return None


def _linear_f32(x: torch.Tensor, w_key: str, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
    w = weights[w_key].to(device=x.device, dtype=torch.float32)
    y = x @ w.T
    b_key = f"{w_key[:-len('.weight')]}.bias"
    if b_key in weights:
        y = y + weights[b_key].to(device=x.device, dtype=torch.float32)
    return y


def _infer_mla_kv_rank(
    weights: Mapping[str, torch.Tensor],
    kv_a_key: str,
    kv_b_key: str | None,
    kv_a_ln_k: str | None,
    kv_lora_rank: int | None,
    qk_rope_head_dim: int | None,
) -> int:
    if kv_lora_rank is not None and kv_lora_rank > 0:
        return int(kv_lora_rank)
    if kv_b_key is not None and weights[kv_b_key].ndim == 2:
        return int(weights[kv_b_key].shape[1])
    if kv_a_ln_k is not None:
        return int(weights[kv_a_ln_k].shape[0])
    total = int(weights[kv_a_key].shape[0])
    if qk_rope_head_dim is not None and 0 < qk_rope_head_dim < total:
        return total - int(qk_rope_head_dim)
    return total


def _compute_mla_sdpa(
    q_out: torch.Tensor,
    kv_b_out: torch.Tensor,
    k_pe: torch.Tensor | None,
    *,
    o_in_dim: int,
    num_attention_heads: int | None,
    num_kv_heads: int | None,
    head_dim: int | None,
    qk_nope_head_dim: int | None,
    qk_rope_head_dim: int | None,
    v_head_dim: int | None,
) -> torch.Tensor | None:
    b, s, q_tot = q_out.shape
    rope_d = int(k_pe.shape[-1]) if k_pe is not None else int(qk_rope_head_dim or 0)
    if qk_nope_head_dim is not None and qk_rope_head_dim is not None:
        qk_hd = int(qk_nope_head_dim) + int(qk_rope_head_dim)
        n_heads = max(1, q_tot // qk_hd)
    elif v_head_dim is not None and v_head_dim > 0 and o_in_dim % v_head_dim == 0:
        n_heads = max(1, o_in_dim // int(v_head_dim))
        qk_hd = q_tot // n_heads
    elif num_attention_heads is not None and num_attention_heads > 0 and q_tot % num_attention_heads == 0:
        n_heads = int(num_attention_heads)
        qk_hd = q_tot // n_heads
    elif head_dim is not None and head_dim > 0 and o_in_dim % head_dim == 0:
        n_heads = max(1, o_in_dim // int(head_dim))
        qk_hd = q_tot // n_heads
    else:
        n_heads = max(1, int(num_kv_heads or 1))
        qk_hd = q_tot // n_heads

    if n_heads <= 0 or n_heads * qk_hd != q_tot or int(kv_b_out.shape[-1]) % n_heads != 0:
        return None
    nope_d = qk_hd - rope_d
    kvb_per_head = int(kv_b_out.shape[-1]) // n_heads
    v_d = kvb_per_head - nope_d
    if nope_d < 0 or v_d <= 0 or n_heads * v_d != o_in_dim:
        return None

    kvb_4d = kv_b_out.reshape(b, s, n_heads, nope_d + v_d)
    k_nope = kvb_4d[..., :nope_d]
    v_h = kvb_4d[..., nope_d:]
    if k_pe is not None and rope_d > 0:
        k_h = torch.cat((k_nope, k_pe.reshape(b, s, 1, rope_d).expand(b, s, n_heads, rope_d)), dim=-1)
    else:
        k_h = k_nope
    sdpa = F.scaled_dot_product_attention(
        q_out.reshape(b, s, n_heads, qk_hd).transpose(1, 2),
        k_h.transpose(1, 2),
        v_h.transpose(1, 2),
        is_causal=(s > 1),
    )
    return sdpa.transpose(1, 2).reshape(b, s, o_in_dim)


def compute_decoder_stage_activations(
    hidden_states: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    *,
    online_transforms: list[dict[str, Any]] | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    is_mla: bool = False,
    num_attention_heads: int | None = None,
    kv_lora_rank: int | None = None,
    qk_nope_head_dim: int | None = None,
    qk_rope_head_dim: int | None = None,
    v_head_dim: int | None = None,
    rope_theta: float | None = None,
    rms_norm_eps: float = 1e-6,
) -> dict[str, torch.Tensor | None]:
    """Compute per-stage decoder activations (input_layernorm -> MLA/GQA attention -> post_attention_layernorm)."""
    if hidden_states.ndim == 1:
        x_3d = hidden_states.unsqueeze(0).unsqueeze(0).to(torch.float32)
    elif hidden_states.ndim == 2:
        x_3d = hidden_states.unsqueeze(0).to(torch.float32)
    else:
        x_3d = hidden_states.reshape(-1, hidden_states.shape[-2], hidden_states.shape[-1]).to(torch.float32)

    b, s, h_dim = x_3d.shape
    in_norm_k = _find_key_ending(weights, ("input_layernorm.weight", ".ln_1.weight"))
    h_attn_in = _apply_rmsnorm(x_3d, weights[in_norm_k]) if in_norm_k is not None else x_3d

    kv_a_key = _find_key_ending(weights, ("self_attn.kv_a_proj_with_mqa.weight", "kv_a_proj_with_mqa.weight"))
    q_a_key = _find_key_ending(weights, ("self_attn.q_a_proj.weight", "q_a_proj.weight"))
    q_a_ln_k = _find_key_ending(weights, ("self_attn.q_a_layernorm.weight", "q_a_layernorm.weight"))
    q_b_key = _find_key_ending(weights, ("self_attn.q_b_proj.weight", "q_b_proj.weight"))
    q_key = _find_key_ending(weights, ("self_attn.q_proj.weight", "q_proj.weight"))
    k_key = _find_key_ending(weights, ("self_attn.k_proj.weight", "k_proj.weight"))
    v_key = _find_key_ending(weights, ("self_attn.v_proj.weight", "v_proj.weight"))
    kv_a_ln_k = _find_key_ending(weights, ("self_attn.kv_a_layernorm.weight", "kv_a_layernorm.weight"))
    kv_b_key = _find_key_ending(weights, ("self_attn.kv_b_proj.weight", "kv_b_proj.weight"))
    o_key = _find_key_ending(weights, ("self_attn.o_proj.weight", "o_proj.weight"))

    q_b_in: torch.Tensor | None = None
    kv_b_in: torch.Tensor | None = None
    k_pe: torch.Tensor | None = None
    o_proj_in: torch.Tensor | None = None

    if kv_a_key is not None or is_mla:
        q_out: torch.Tensor | None = None
        if q_a_key is not None and int(weights[q_a_key].shape[1]) == h_attn_in.shape[-1]:
            q_a_out = _linear_f32(h_attn_in, q_a_key, weights)
            q_b_in = _apply_rmsnorm(q_a_out, weights[q_a_ln_k]) if q_a_ln_k is not None else q_a_out
            if q_b_key is not None and int(weights[q_b_key].shape[1]) == q_b_in.shape[-1]:
                q_out = _linear_f32(q_b_in, q_b_key, weights)
        elif q_key is not None and int(weights[q_key].shape[1]) == h_attn_in.shape[-1]:
            q_out = _linear_f32(h_attn_in, q_key, weights)

        if kv_a_key is not None and int(weights[kv_a_key].shape[1]) == h_attn_in.shape[-1]:
            kv_a_out = _linear_f32(h_attn_in, kv_a_key, weights)
            eff_rank = _infer_mla_kv_rank(weights, kv_a_key, kv_b_key, kv_a_ln_k, kv_lora_rank, qk_rope_head_dim)
            if 0 < eff_rank < int(kv_a_out.shape[-1]):
                c_kv_raw, k_pe = kv_a_out[..., :eff_rank], kv_a_out[..., eff_rank:]
            else:
                c_kv_raw, k_pe = kv_a_out, None
            kv_b_in = _apply_rmsnorm(c_kv_raw, weights[kv_a_ln_k]) if kv_a_ln_k is not None else c_kv_raw

        if o_key is not None:
            o_in_dim = int(weights[o_key].shape[1])
            if (
                q_out is not None
                and kv_b_key is not None
                and kv_b_in is not None
                and int(weights[kv_b_key].shape[1]) == kv_b_in.shape[-1]
            ):
                kv_b_out = _linear_f32(kv_b_in, kv_b_key, weights)
                o_proj_in = _compute_mla_sdpa(
                    q_out,
                    kv_b_out,
                    k_pe,
                    o_in_dim=o_in_dim,
                    num_attention_heads=num_attention_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                )
            elif q_out is not None and int(q_out.shape[-1]) == o_in_dim:
                o_proj_in = q_out
    elif (
        q_key is not None
        and k_key is not None
        and v_key is not None
        and int(weights[q_key].shape[1]) == h_attn_in.shape[-1]
        and int(weights[k_key].shape[1]) == h_attn_in.shape[-1]
        and int(weights[v_key].shape[1]) == h_attn_in.shape[-1]
    ):
        q_out = _linear_f32(h_attn_in, q_key, weights)
        k_out = _linear_f32(h_attn_in, k_key, weights)
        v_out = _linear_f32(h_attn_in, v_key, weights)
        if online_transforms:
            v_out = apply_online_transforms(v_out, {v_key[: -len(".weight")]}, "output", weights, online_transforms)

        q_dim, k_dim, v_dim = int(q_out.shape[-1]), int(k_out.shape[-1]), int(v_out.shape[-1])
        o_in_dim = int(weights[o_key].shape[1]) if o_key is not None else q_dim
        if head_dim is not None and head_dim > 0 and q_dim % head_dim == 0 and k_dim % head_dim == 0 and v_dim % head_dim == 0:
            eff_hd = int(head_dim)
        elif num_kv_heads is not None and num_kv_heads > 0 and k_dim % num_kv_heads == 0:
            eff_hd = k_dim // int(num_kv_heads)
        elif num_attention_heads is not None and num_attention_heads > 0 and q_dim % num_attention_heads == 0:
            eff_hd = q_dim // int(num_attention_heads)
        else:
            eff_hd = max(1, math.gcd(q_dim, math.gcd(k_dim, v_dim)))

        num_q_heads = max(1, q_dim // eff_hd)
        eff_kv_heads = max(1, k_dim // eff_hd)
        v_hd = max(1, v_dim // eff_kv_heads)
        q_norm_k = _find_key_ending(weights, ("self_attn.q_norm.weight", "q_norm.weight"))
        k_norm_k = _find_key_ending(weights, ("self_attn.k_norm.weight", "k_norm.weight"))
        q_out, k_out = apply_qk_norm_and_rope(
            q_out,
            k_out,
            head_dim=eff_hd,
            q_norm_w=weights.get(q_norm_k) if q_norm_k is not None else None,
            k_norm_w=weights.get(k_norm_k) if k_norm_k is not None else None,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
        )
        if (
            num_q_heads * eff_hd == q_dim
            and eff_kv_heads * eff_hd == k_dim
            and eff_kv_heads * v_hd == v_dim
            and num_q_heads % eff_kv_heads == 0
        ):
            q_h = q_out.reshape(b, s, num_q_heads, eff_hd).transpose(1, 2)
            k_h = k_out.reshape(b, s, eff_kv_heads, eff_hd).transpose(1, 2)
            v_h = v_out.reshape(b, s, eff_kv_heads, v_hd).transpose(1, 2)
            if eff_kv_heads != num_q_heads:
                rep = num_q_heads // eff_kv_heads
                k_h = k_h.repeat_interleave(rep, dim=1)
                v_h = v_h.repeat_interleave(rep, dim=1)
            sdpa = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=(s > 1))
            o_proj_in = sdpa.transpose(1, 2).reshape(b, s, num_q_heads * v_hd)
            if o_key is not None and int(o_proj_in.shape[-1]) != o_in_dim:
                o_proj_in = v_out if v_dim == o_in_dim else None

    if o_key is not None and o_proj_in is not None and int(o_proj_in.shape[-1]) == int(weights[o_key].shape[1]):
        o_in_eff = (
            apply_online_transforms(o_proj_in, {o_key[: -len(".weight")]}, "input", weights, online_transforms)
            if online_transforms
            else o_proj_in
        )
        attn_out = _linear_f32(o_in_eff, o_key, weights)
        post_attn_x = x_3d + attn_out if int(attn_out.shape[-1]) == h_dim else x_3d
    else:
        post_attn_x = x_3d

    post_norm_k = _find_key_ending(weights, ("post_attention_layernorm.weight", ".ln_2.weight"))
    h_mlp_in = _apply_rmsnorm(post_attn_x, weights[post_norm_k]) if post_norm_k is not None else post_attn_x

    return {
        "h_attn_in": h_attn_in,
        "q_b_in": q_b_in,
        "kv_b_in": kv_b_in,
        "k_pe": k_pe,
        "o_proj_in": o_proj_in,
        "post_attn_x": post_attn_x,
        "h_mlp_in": h_mlp_in,
    }


def compute_moe_router_indices(
    weights: Mapping[str, torch.Tensor],
    hidden_states: torch.Tensor,
    expert_ids: list[int],
    *,
    top_k: int = 2,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    is_mla: bool = False,
    num_attention_heads: int | None = None,
    kv_lora_rank: int | None = None,
    qk_nope_head_dim: int | None = None,
    qk_rope_head_dim: int | None = None,
    v_head_dim: int | None = None,
) -> dict[int, torch.Tensor] | None:
    """Compute top-k MoE router token index lists per expert using post-attention RMSNorm hidden states."""
    router_key = _find_key_ending(weights, (".mlp.gate.weight", "mlp.gate.weight"))
    if router_key is None or hidden_states.numel() == 0 or not hidden_states.is_floating_point():
        return None
    stages = compute_decoder_stage_activations(
        hidden_states,
        weights,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        is_mla=is_mla,
        num_attention_heads=num_attention_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
    )
    h_mlp_in = stages["h_mlp_in"]
    assert h_mlp_in is not None
    flat_mlp = h_mlp_in.reshape(-1, h_mlp_in.shape[-1])
    if flat_mlp.shape[-1] != int(weights[router_key].shape[1]):
        return None
    logits = _linear_f32(flat_mlp, router_key, weights)
    probs = F.softmax(logits, dim=-1)
    k = max(1, min(int(top_k), int(probs.shape[-1])))
    _, topk_idx = torch.topk(probs, k=k, dim=-1)
    return {
        eid: (topk_idx == eid).any(dim=-1).nonzero(as_tuple=False).reshape(-1)
        for eid in expert_ids
    }


def compute_module_calibration_input(
    key: str,
    base_x: torch.Tensor | None,
    weights: Mapping[str, torch.Tensor],
    *,
    online_transforms: list[dict[str, Any]] | None = None,
    unit_name: str | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    is_mla: bool = False,
    num_attention_heads: int | None = None,
    kv_lora_rank: int | None = None,
    qk_nope_head_dim: int | None = None,
    qk_rope_head_dim: int | None = None,
    v_head_dim: int | None = None,
    full_x: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    precomputed_ctx: dict[str, Any] | None = None,
) -> torch.Tensor | None:
    """Compute effective input activation for any decoder/lm_head submodule with online rotations applied."""
    if base_x is None or base_x.numel() == 0:
        return base_x
    w = weights.get(key)
    if w is None or w.ndim != 2:
        return base_x

    orig_dtype = base_x.dtype
    stem = key[: -len(".weight")] if key.endswith(".weight") else key
    is_lm = unit_name == "lm_head" or stem == "lm_head"
    target_aliases = {stem, unit_name, "lm_head"} if is_lm and unit_name is not None else ({stem, "lm_head"} if is_lm else {stem})

    is_attn_in = key.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "q_a_proj.weight", "kv_a_proj_with_mqa.weight"))
    is_q_b = key.endswith("q_b_proj.weight")
    is_kv_b = key.endswith("kv_b_proj.weight")
    is_o = key.endswith("o_proj.weight")
    is_gate_router = key.endswith(".mlp.gate.weight") or key == "mlp.gate.weight"
    is_mlp_in = key.endswith(("gate_proj.weight", "up_proj.weight"))
    is_down = key.endswith("down_proj.weight")

    act_x: torch.Tensor = base_x
    if is_attn_in or is_q_b or is_kv_b or is_o or is_gate_router or is_mlp_in or is_down:
        src_x = full_x if full_x is not None else base_x
        if precomputed_ctx is not None and "stages" in precomputed_ctx:
            stages = precomputed_ctx["stages"]
        else:
            stages = compute_decoder_stage_activations(
                src_x,
                weights,
                online_transforms=online_transforms,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                is_mla=is_mla,
                num_attention_heads=num_attention_heads,
                kv_lora_rank=kv_lora_rank,
                qk_nope_head_dim=qk_nope_head_dim,
                qk_rope_head_dim=qk_rope_head_dim,
                v_head_dim=v_head_dim,
            )
            if precomputed_ctx is not None:
                precomputed_ctx["stages"] = stages

        if is_attn_in:
            act_x = stages["h_attn_in"] if stages["h_attn_in"] is not None else base_x
        elif is_q_b:
            act_x = stages["q_b_in"] if stages["q_b_in"] is not None else base_x
        elif is_kv_b:
            act_x = stages["kv_b_in"] if stages["kv_b_in"] is not None else base_x
        elif is_o:
            act_x = stages["o_proj_in"] if stages["o_proj_in"] is not None else base_x
        elif is_gate_router:
            act_x = stages["h_mlp_in"] if stages["h_mlp_in"] is not None else base_x
        elif is_mlp_in:
            mlp_in = stages["h_mlp_in"] if stages["h_mlp_in"] is not None else base_x
            if token_indices is not None:
                flat_mlp = mlp_in.reshape(-1, mlp_in.shape[-1])
                act_x = flat_mlp[token_indices.reshape(-1).long()]
            else:
                act_x = mlp_in
        elif is_down:
            prefix = key[: -len("down_proj.weight")]
            gate_w = weights.get(f"{prefix}gate_proj.weight")
            up_w = weights.get(f"{prefix}up_proj.weight")
            if gate_w is not None or up_w is not None:
                mlp_in = stages["h_mlp_in"] if stages["h_mlp_in"] is not None else base_x
                flat_mlp = mlp_in.reshape(-1, mlp_in.shape[-1]).to(torch.float32)
                if token_indices is not None:
                    flat_mlp = flat_mlp[token_indices.reshape(-1).long()]
                if gate_w is not None and up_w is not None and int(gate_w.shape[1]) == flat_mlp.shape[-1]:
                    g = _linear_f32(flat_mlp, f"{prefix}gate_proj.weight", weights)
                    u = _linear_f32(flat_mlp, f"{prefix}up_proj.weight", weights)
                    act_x = F.silu(g) * u
                elif gate_w is not None and int(gate_w.shape[1]) == flat_mlp.shape[-1]:
                    act_x = F.silu(_linear_f32(flat_mlp, f"{prefix}gate_proj.weight", weights))
                elif up_w is not None and int(up_w.shape[1]) == flat_mlp.shape[-1]:
                    act_x = F.silu(_linear_f32(flat_mlp, f"{prefix}up_proj.weight", weights))

    if token_indices is None and base_x.ndim == 2 and act_x.ndim >= 3:
        act_x = act_x.reshape(-1, act_x.shape[-1])
    if orig_dtype.is_floating_point and act_x.dtype != orig_dtype:
        act_x = act_x.to(dtype=orig_dtype)

    if online_transforms:
        act_x = apply_online_transforms(act_x, target_aliases, "input", weights, online_transforms)
    return act_x


def resolve_backend_calibration_input(
    key: str,
    calib_inputs: ActivationBatch | None,
    unit_weights: Mapping[str, torch.Tensor],
    online_transforms: list[dict[str, Any]],
    unit_name: str,
    expert_id: int | None,
    is_dead: bool,
    kwargs: Mapping[str, Any],
    precomputed_ctx: dict[str, Any],
) -> torch.Tensor | None:
    """Resolve and rotate calibration input for one backend linear module, or None if dead expert."""
    if is_dead:
        return None
    base_x, _ = slice_expert_activations(calib_inputs, expert_id)
    tok_idx = (
        calib_inputs.router_indices.get(expert_id)
        if (expert_id is not None and calib_inputs is not None and calib_inputs.router_indices is not None)
        else None
    )
    full_x = calib_inputs.hidden_states if calib_inputs is not None else None
    return compute_module_calibration_input(
        key,
        base_x,
        unit_weights,
        online_transforms=online_transforms,
        unit_name=unit_name,
        num_kv_heads=kwargs.get("num_kv_heads"),
        head_dim=kwargs.get("head_dim"),
        is_mla=bool(kwargs.get("is_mla", False)),
        num_attention_heads=kwargs.get("num_attention_heads"),
        kv_lora_rank=kwargs.get("kv_lora_rank"),
        qk_nope_head_dim=kwargs.get("qk_nope_head_dim"),
        qk_rope_head_dim=kwargs.get("qk_rope_head_dim"),
        v_head_dim=kwargs.get("v_head_dim"),
        full_x=full_x,
        token_indices=tok_idx,
        precomputed_ctx=precomputed_ctx,
    )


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
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict | None, list[str]]:
    """Calibrate KV cache scales on decoder attention projections when KVCacheConfig is set."""
    if kv_cfg is None or unit.kind != "decoder":
        return {}, None, []

    k_key = next((k for k in weights if k.endswith("k_proj.weight") and weights[k].ndim == 2), None)
    v_key = next((k for k in weights if k.endswith("v_proj.weight") and weights[k].ndim == 2), None)
    mla_key = next((k for k in weights if k.endswith("kv_a_proj_with_mqa.weight") and weights[k].ndim == 2), None)

    if k_key is None and mla_key is None:
        return {}, None, []

    in_norm_k = _find_key_ending(weights, ("input_layernorm.weight", ".ln_1.weight"))

    if is_mla or mla_key is not None:
        ref_key = mla_key or k_key
        assert ref_key is not None
        attn_prefix = ref_key.rsplit(".", 2)[0]
        kv_b_key = _find_key_ending(weights, ("self_attn.kv_b_proj.weight", "kv_b_proj.weight"))
        kv_a_ln_k = _find_key_ending(weights, ("self_attn.kv_a_layernorm.weight", "kv_a_layernorm.weight"))
        eff_kv_rank = _infer_mla_kv_rank(weights, ref_key, kv_b_key, kv_a_ln_k, kv_lora_rank, qk_rope_head_dim)
        eff_heads = 1
        eff_head_dim = eff_kv_rank
        calibrator = KVCacheCalibrator(kv_cfg, eff_heads, eff_head_dim, is_mla=True)
        if not calibrator.is_dynamic:
            if calib_inputs is None or calib_inputs.hidden_states.numel() == 0:
                return {}, None, [
                    f"Skipping static KV cache calibration for {unit.name!r}: empty calibration activations."
                ]
            x_f32 = calib_inputs.hidden_states.to(torch.float32)
            h_in = _apply_rmsnorm(x_f32, weights[in_norm_k]) if in_norm_k is not None else x_f32
            kv_a_out = _linear_f32(h_in, ref_key, weights)
            if 0 < eff_kv_rank < int(kv_a_out.shape[-1]):
                c_kv, k_pe = kv_a_out[..., :eff_kv_rank], kv_a_out[..., eff_kv_rank:]
            else:
                c_kv, k_pe = kv_a_out, None
            if kv_a_ln_k is not None:
                c_kv = _apply_rmsnorm(c_kv, weights[kv_a_ln_k])
            if (
                k_pe is not None
                and kv_cfg.strategy == "group"
                and kv_cfg.group_size
                and int(k_pe.shape[-1]) % int(kv_cfg.group_size) != 0
            ):
                calibrator.observe(c_kv)
            else:
                calibrator.observe(c_kv, k_pe=k_pe)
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
        h_in = _apply_rmsnorm(x_f32, weights[in_norm_k]) if in_norm_k is not None else x_f32
        k_act = _linear_f32(h_in, k_key, weights)
        v_act = _linear_f32(h_in, v_key, weights) if v_key is not None else None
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
        unit_weights = kwargs.get("unit_weights") or work_weights
        eff_online = online_transforms or list(kwargs.get("unit_online_transforms") or ())
        precomputed_ctx: dict[str, Any] = {}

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
            _, is_dead = slice_expert_activations(calib_inputs, expert_id)
            act_x = resolve_backend_calibration_input(
                key, calib_inputs, unit_weights, eff_online, unit.name, expert_id, is_dead, kwargs, precomputed_ctx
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
