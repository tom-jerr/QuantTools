from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from quantools.io.decoder import BlockFP8Decoder
from quantools.schema.types import QuantizedUnitResult

_CANONICAL_FORMATS = frozenset({"pack-quantized", "int-quantized", "float-quantized", "dense"})
_STALE_SCALE_SUFFIXES = (
    ".weight_scale_inv",
    ".weight_scale",
    ".weight_global_scale",
    ".global_scale",
    ".weight_zero_point",
    ".weight_packed",
    ".weight_shape",
    ".input_scale",
    ".input_zero_point",
)
_FLOAT_DENSE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def pack_int4_to_int32(qweight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 4-bit integer/FP4 codes (8 values per int32 along dim=-1) into compressed-tensors layout."""
    if qweight.ndim < 1:
        raise ValueError(f"Expected tensor with at least 1 dimension, got shape {tuple(qweight.shape)}")
    if qweight.is_floating_point() or qweight.dtype == torch.bool:
        raise TypeError(f"pack_int4_to_int32 requires integer/uint8 quantized codes, got dtype {qweight.dtype}")

    orig_shape = tuple(int(d) for d in qweight.shape)
    weight_shape = torch.tensor(orig_shape, dtype=torch.int64)
    in_features = orig_shape[-1]
    if qweight.numel() == 0:
        packed_cols = math.ceil(in_features / 8)
        empty_packed = torch.empty((*orig_shape[:-1], packed_cols), dtype=torch.int32, device=qweight.device)
        return empty_packed, weight_shape

    q_i32 = qweight.detach().to(torch.int32)
    q_min = int(q_i32.min().item())
    q_max = int(q_i32.max().item())
    if q_min < -8 or q_max > 15:
        raise ValueError(
            f"4-bit quantized values must be in [-8, 15], got range [{q_min}, {q_max}]"
        )

    pad_cols = (8 - (in_features % 8)) % 8
    if pad_cols > 0:
        q_i32 = F.pad(q_i32, (0, pad_cols), value=0)

    nibbles = (q_i32 & 0x0F).reshape(*orig_shape[:-1], -1, 8)
    packed = torch.zeros(nibbles.shape[:-1], dtype=torch.int32, device=qweight.device)
    for idx in range(8):
        packed = packed | (nibbles[..., idx] << (4 * idx))
    return packed, weight_shape


def unpack_int32_to_int4(
    weight_packed: torch.Tensor,
    weight_shape: torch.Tensor,
    *,
    signed: bool = True,
) -> torch.Tensor:
    """Unpack int32 8-nibble compressed-tensors weights back to int8 (signed) or uint8 (unsigned)."""
    if weight_packed.dtype != torch.int32:
        raise TypeError(f"Expected weight_packed dtype int32, got {weight_packed.dtype}")

    target_shape = tuple(int(d) for d in weight_shape.detach().cpu().tolist())
    if len(target_shape) != weight_packed.ndim:
        raise ValueError(
            f"Rank mismatch: weight_packed has ndim={weight_packed.ndim}, weight_shape={target_shape}"
        )
    if target_shape[:-1] != tuple(weight_packed.shape[:-1]):
        raise ValueError(
            f"Leading shape mismatch: weight_packed={tuple(weight_packed.shape)}, weight_shape={target_shape}"
        )

    in_features = target_shape[-1]
    expected_packed_cols = math.ceil(in_features / 8)
    if weight_packed.shape[-1] < expected_packed_cols:
        raise ValueError(
            f"Packed columns ({weight_packed.shape[-1]}) smaller than ceil({in_features}/8)={expected_packed_cols}"
        )

    if math.prod(target_shape) == 0:
        out_dtype = torch.int8 if signed else torch.uint8
        return torch.empty(target_shape, dtype=out_dtype, device=weight_packed.device)

    shifts = torch.arange(0, 32, 4, device=weight_packed.device, dtype=torch.int32)
    codes = ((weight_packed.unsqueeze(-1) >> shifts) & 0x0F).reshape(
        *weight_packed.shape[:-1], weight_packed.shape[-1] * 8
    )
    codes = codes[..., :in_features]
    if signed:
        return torch.where(codes >= 8, codes - 16, codes).to(torch.int8)
    return codes.to(torch.uint8)


def _infer_group_format(group: dict[str, Any]) -> str:
    weights = group.get("weights")
    if isinstance(weights, dict):
        if weights.get("ignore"):
            return "dense"
        w_bits = weights.get("num_bits")
        w_type = weights.get("type")
        if w_type == "float" and w_bits == 8:
            return "float-quantized"
        if w_bits is not None and int(w_bits) <= 4:
            return "pack-quantized"
        if w_bits is not None:
            return "int-quantized"
    fmt = group.get("format", "dense")
    if fmt not in _CANONICAL_FORMATS:
        raise ValueError(f"Unsupported compressed-tensors group format: {fmt!r}")
    return str(fmt)


def _detect_preserved_source_format(stem: str, tensors: dict[str, torch.Tensor]) -> str:
    if f"{stem}.weight_scale_inv" in tensors:
        return "block_fp8"
    if f"{stem}.weight_packed" in tensors:
        return "pack_quantized"
    w = tensors.get(f"{stem}.weight")
    if f"{stem}.weight_scale" in tensors:
        return "fp4" if (w is not None and w.dtype == torch.uint8) else "scaled"
    if w is not None:
        return str(w.dtype).replace("torch.", "")
    return "unknown"


def _strip_stale_quant_keys(stem: str, tensors: dict[str, torch.Tensor]) -> None:
    for suffix in _STALE_SCALE_SUFFIXES:
        tensors.pop(f"{stem}{suffix}", None)


def _upcast_ignored_module_to_bf16(stem: str, tensors: dict[str, torch.Tensor]) -> None:
    w_key = f"{stem}.weight"
    scale_inv_key = f"{stem}.weight_scale_inv"
    gscale_key = f"{stem}.weight_global_scale"
    if w_key in tensors:
        w = tensors[w_key]
        if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and scale_inv_key in tensors:
            scale_inv = tensors[scale_inv_key]
            meta: dict[str, Any] = {"target_dtype": torch.bfloat16}
            if w.ndim == 2 and scale_inv.ndim == 2:
                m, n = w.shape
                if tuple(scale_inv.shape) != (math.ceil(m / 128), math.ceil(n / 128)):
                    meta["block_size"] = (math.ceil(m / scale_inv.shape[0]), math.ceil(n / scale_inv.shape[1]))
            decoded = BlockFP8Decoder().decode(w, scale_inv, tensors.get(gscale_key), meta)
            tensors[w_key] = decoded
        elif w.dtype != torch.bfloat16:
            tensors[w_key] = w.to(torch.bfloat16)
    _strip_stale_quant_keys(stem, tensors)


def _pack_module_weights(stem: str, tensors: dict[str, torch.Tensor]) -> None:
    packed_key = f"{stem}.weight_packed"
    shape_key = f"{stem}.weight_shape"
    w_key = f"{stem}.weight"
    if packed_key in tensors:
        if shape_key not in tensors:
            raise ValueError(f"Missing {shape_key!r} alongside pre-packed {packed_key!r}")
        tensors[packed_key] = tensors[packed_key].to(torch.int32)
        tensors[shape_key] = tensors[shape_key].to(torch.int64)
        tensors.pop(w_key, None)
    elif w_key in tensors:
        qw = tensors.pop(w_key)
        packed, w_shape = pack_int4_to_int32(qw)
        tensors[packed_key] = packed
        tensors[shape_key] = w_shape
    # Never carry stale source Block-FP8 scale_inv into a re-quantized module.
    tensors.pop(f"{stem}.weight_scale_inv", None)


def format_unit_tensors(result: QuantizedUnitResult) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Pack unit tensors into compressed-tensors >= 0.9 layout and normalize per-unit metadata."""
    out_tensors: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in result.tensors.items()}
    seen_targets: dict[str, str] = {}
    formatted_groups: dict[str, dict[str, Any]] = {}
    ignore_targets: list[str] = []
    ignore_records: list[dict[str, Any]] = []

    for idx, raw_group in enumerate(result.config_groups):
        group = dict(raw_group)
        group_name = str(group.pop("group_name", f"{result.unit_name}:group_{idx}"))
        targets = list(group.get("targets", []))
        for target in targets:
            if target in seen_targets:
                raise ValueError(
                    f"Overlapping target {target!r} within unit {result.unit_name!r}: "
                    f"in both {seen_targets[target]!r} and {group_name!r}"
                )
            seen_targets[target] = group_name

        weights_cfg = group.get("weights")
        is_ignored = isinstance(weights_cfg, dict) and bool(weights_cfg.get("ignore", False))

        if is_ignored:
            eff_ignore_mode = str(group.get("ignore_mode") or result.ignore_mode or "preserve_source")
            keep_as_dense = True
            for stem in targets:
                if stem not in ignore_targets:
                    ignore_targets.append(stem)
                if eff_ignore_mode == "upcast_bf16":
                    _upcast_ignored_module_to_bf16(stem, out_tensors)
                    ignore_records.append(
                        {
                            "target": stem,
                            "ignore_mode": "upcast_bf16",
                            "source_format": "bfloat16",
                        }
                    )
                elif eff_ignore_mode == "preserve_source":
                    src_fmt = _detect_preserved_source_format(stem, out_tensors)
                    w = out_tensors.get(f"{stem}.weight")
                    has_aux_scale = (
                        f"{stem}.weight_scale_inv" in out_tensors
                        or f"{stem}.weight_scale" in out_tensors
                        or f"{stem}.weight_packed" in out_tensors
                    )
                    if has_aux_scale or (w is not None and w.dtype not in _FLOAT_DENSE_DTYPES):
                        keep_as_dense = False
                    ignore_records.append(
                        {
                            "target": stem,
                            "ignore_mode": "preserve_source",
                            "source_format": src_fmt,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported ignore_mode: {eff_ignore_mode!r}")

            if keep_as_dense:
                group["format"] = "dense"
                formatted_groups[group_name] = group
            continue

        fmt = _infer_group_format(group)
        group["format"] = fmt
        if fmt == "pack-quantized":
            for stem in targets:
                _pack_module_weights(stem, out_tensors)
        elif fmt in ("int-quantized", "float-quantized"):
            for stem in targets:
                out_tensors.pop(f"{stem}.weight_scale_inv", None)
        elif fmt == "dense":
            for stem in targets:
                _strip_stale_quant_keys(stem, out_tensors)

        formatted_groups[group_name] = group

    meta: dict[str, Any] = {
        "unit_name": result.unit_name,
        "config_groups": formatted_groups,
        "ignore": ignore_targets,
        "ignore_records": ignore_records,
        "kv_scheme": result.kv_scheme,
        "online_transforms": list(result.online_transforms),
        "fused_records": list(result.fused_records),
        "warnings": list(result.warnings),
        "ignore_mode": result.ignore_mode,
    }
    return out_tensors, meta
