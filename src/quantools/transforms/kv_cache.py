from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from quantools.schema.recipe import KVCacheConfig

_FP8_SPECS: dict[str, tuple[torch.dtype, float]] = {
    "fp8_e4m3": (torch.float8_e4m3fn, 448.0),
    "fp8_e5m2": (torch.float8_e5m2, 57344.0),
}
_MAX_BUFFERED_SAMPLES = 131_072


@dataclass
class KVCalibResult:
    scales: dict[str, torch.Tensor] = field(default_factory=dict)
    zero_points: dict[str, torch.Tensor] = field(default_factory=dict)
    scheme_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SlotStats:
    min_val: torch.Tensor | None = None
    max_val: torch.Tensor | None = None
    samples: torch.Tensor | None = None


class KVCacheCalibrator:
    """Multi-granularity KV cache scale/zero-point calibrator (6 granularities + MLA)."""

    def __init__(
        self,
        cfg: KVCacheConfig,
        num_kv_heads: int,
        head_dim: int,
        is_mla: bool = False,
    ) -> None:
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if not (0.0 < cfg.percentile <= 100.0):
            raise ValueError(f"percentile must be in (0, 100], got {cfg.percentile}")

        if cfg.strategy == "group":
            if cfg.group_size is None or cfg.group_size <= 0:
                raise ValueError(f"1D KV group strategy requires positive group_size, got {cfg.group_size}")
            if head_dim % cfg.group_size != 0:
                raise ValueError(
                    f"1D KV group strategy requires head_dim ({head_dim}) to be divisible by "
                    f"group_size ({cfg.group_size})"
                )

        if cfg.strategy == "block":
            if cfg.block_shape is None or len(cfg.block_shape) != 2 or any(v <= 0 for v in cfg.block_shape):
                raise ValueError(
                    f"2D KV block strategy requires positive block_shape=[block_t, block_d], got {cfg.block_shape}"
                )
            if head_dim % cfg.block_shape[1] != 0:
                raise ValueError(
                    f"2D KV block strategy requires head_dim ({head_dim}) to be divisible by "
                    f"block_d ({cfg.block_shape[1]})"
                )

        if cfg.type == "float":
            if cfg.bits != 8 or cfg.float_dtype not in _FP8_SPECS:
                raise ValueError(
                    f"Float KV cache requires bits=8 and float_dtype in {tuple(_FP8_SPECS)}, "
                    f"got bits={cfg.bits}, float_dtype={cfg.float_dtype!r}"
                )
        elif not (2 <= cfg.bits <= 8):
            raise ValueError(f"Integer KV cache bits must be in [2, 8], got {cfg.bits}")

        self.cfg = cfg
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.is_mla = is_mla
        self.is_dynamic = bool(cfg.dynamic or cfg.strategy in ("token", "block"))
        self._slots: dict[str, _SlotStats] = {}
        self._observed_any = False

    def _normalize_standard(self, tensor: torch.Tensor) -> torch.Tensor:
        h, d = self.num_kv_heads, self.head_dim
        if tensor.ndim == 4:
            if tensor.shape[2] == h and tensor.shape[3] == d:
                return tensor.reshape(-1, h, d).to(torch.float32)
            if tensor.shape[1] == h and tensor.shape[3] == d:
                return tensor.transpose(1, 2).reshape(-1, h, d).to(torch.float32)
        elif tensor.ndim == 3:
            if tensor.shape[1] == h and tensor.shape[2] == d:
                return tensor.to(torch.float32)
            if tensor.shape[2] == h * d:
                return tensor.reshape(-1, h, d).to(torch.float32)
        elif tensor.ndim == 2 and tensor.shape[1] == h * d:
            return tensor.reshape(-1, h, d).to(torch.float32)
        raise ValueError(
            f"Cannot reshape KV tensor of shape {tuple(tensor.shape)} to "
            f"(num_kv_heads={h}, head_dim={d})"
        )

    def _normalize_mla(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 2:
            raise ValueError(f"MLA KV tensor must have at least 2 dims, got shape {tuple(tensor.shape)}")
        d_latent = tensor.shape[-1]
        return tensor.reshape(-1, 1, d_latent).to(torch.float32)

    def _group_values(self, x_nhd: torch.Tensor) -> torch.Tensor:
        n, h, d = x_nhd.shape
        strat = self.cfg.strategy
        if strat == "tensor":
            return x_nhd.reshape(1, -1)
        if strat == "head":
            out = x_nhd.permute(1, 0, 2).reshape(h, n * d)
            return out.squeeze(0).unsqueeze(0) if self.is_mla else out
        if strat == "channel":
            out = x_nhd.permute(1, 2, 0).reshape(h, d, n)
            return out.squeeze(0) if self.is_mla else out
        if strat == "group":
            gs = int(self.cfg.group_size or 0)
            if d % gs != 0:
                raise ValueError(
                    f"1D KV group strategy requires dim ({d}) to be divisible by group_size ({gs})"
                )
            out = x_nhd.reshape(n, h, d // gs, gs).permute(1, 2, 0, 3).reshape(h, d // gs, n * gs)
            return out.squeeze(0) if self.is_mla else out
        raise ValueError(f"Static grouping is not valid for dynamic strategy {strat!r}")

    def _record_slot(self, name: str, tensor: torch.Tensor) -> None:
        x_nhd = self._normalize_mla(tensor) if self.is_mla else self._normalize_standard(tensor)
        if self.is_dynamic:
            return

        grouped = self._group_values(x_nhd)
        slot = self._slots.setdefault(name, _SlotStats())
        if self.cfg.observer == "minmax":
            b_min = grouped.amin(dim=-1)
            b_max = grouped.amax(dim=-1)
            slot.min_val = b_min if slot.min_val is None else torch.minimum(slot.min_val, b_min)
            slot.max_val = b_max if slot.max_val is None else torch.maximum(slot.max_val, b_max)
            return

        # Bound per-batch samples before concatenation so quantile/MSE stay O(1) memory.
        if grouped.shape[-1] > _MAX_BUFFERED_SAMPLES:
            stride = math.ceil(grouped.shape[-1] / _MAX_BUFFERED_SAMPLES)
            grouped = grouped[..., ::stride]
        if slot.samples is None:
            slot.samples = grouped
        else:
            combined = torch.cat((slot.samples, grouped), dim=-1)
            if combined.shape[-1] > _MAX_BUFFERED_SAMPLES:
                stride = math.ceil(combined.shape[-1] / _MAX_BUFFERED_SAMPLES)
                combined = combined[..., ::stride]
            slot.samples = combined

    def observe(
        self,
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor | None = None,
        k_pe: torch.Tensor | None = None,
    ) -> None:
        """Observe a batch of K/V (or MLA c_KV + k_pe) activations."""
        self._observed_any = True
        if self.is_mla:
            self._record_slot("kv_latent", k_tensor)
            if k_pe is not None:
                self._record_slot("k_pe", k_pe)
            return

        self._record_slot("k", k_tensor)
        if v_tensor is not None:
            self._record_slot("v", v_tensor)

    def _quant_bounds(self) -> tuple[bool, float, float, float, torch.dtype | None]:
        if self.cfg.type == "float":
            fp_dtype, fp_max = _FP8_SPECS[self.cfg.float_dtype]
            return True, -fp_max, fp_max, fp_max, fp_dtype

        if self.cfg.symmetric:
            qmax = float((1 << (self.cfg.bits - 1)) - 1)
            return True, -qmax, qmax, qmax, None

        qmax_u = float((1 << self.cfg.bits) - 1)
        return False, 0.0, qmax_u, qmax_u, None

    def _scale_zp_from_minmax(
        self,
        v_min: torch.Tensor,
        v_max: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        is_sym, qmin, qmax, denom, _ = self._quant_bounds()
        if is_sym:
            amax = torch.maximum(v_min.abs(), v_max.abs()).clamp(min=1e-12)
            return amax / denom, None

        zeros = torch.zeros_like(v_min)
        r_min = torch.minimum(v_min, zeros)
        r_max = torch.maximum(v_max, zeros)
        scale = (r_max - r_min).clamp(min=1e-12) / float(qmax - qmin)
        zp = torch.round(qmin - r_min / scale).clamp(qmin, qmax).to(torch.int32)
        return scale, zp

    def _fake_quant_grouped(
        self,
        vals: torch.Tensor,
        scale: torch.Tensor,
        zp: torch.Tensor | None,
    ) -> torch.Tensor:
        is_sym, qmin, qmax, _, fp_dtype = self._quant_bounds()
        s_u = scale.unsqueeze(-1)
        if fp_dtype is not None:
            return (vals / s_u).clamp(qmin, qmax).to(fp_dtype).to(torch.float32) * s_u
        if is_sym or zp is None:
            return (vals / s_u).round().clamp(qmin, qmax) * s_u
        zp_u = zp.to(torch.float32).unsqueeze(-1)
        q = (torch.round(vals / s_u) + zp_u).clamp(qmin, qmax)
        return (q - zp_u) * s_u

    def _compute_slot_scale_zp(self, slot: _SlotStats) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.cfg.observer == "minmax":
            assert slot.min_val is not None and slot.max_val is not None
            return self._scale_zp_from_minmax(slot.min_val, slot.max_val)

        assert slot.samples is not None
        vals = slot.samples
        if self.cfg.observer == "percentile":
            q_hi = self.cfg.percentile / 100.0
            is_sym, _, _, _, _ = self._quant_bounds()
            if is_sym:
                amax = torch.quantile(vals.abs(), q_hi, dim=-1)
                return self._scale_zp_from_minmax(-amax, amax)
            q_lo = max(0.0, 1.0 - q_hi)
            v_min = torch.quantile(vals, q_lo, dim=-1)
            v_max = torch.quantile(vals, q_hi, dim=-1)
            return self._scale_zp_from_minmax(v_min, v_max)

        # MSE grid-search observer over range shrink ratios (covering both tight & outlier-clipping bounds)
        base_min = vals.amin(dim=-1)
        base_max = vals.amax(dim=-1)
        best_scale, best_zp = self._scale_zp_from_minmax(base_min, base_max)
        best_mse = (vals - self._fake_quant_grouped(vals, best_scale, best_zp)).pow(2).mean(dim=-1)

        ratios = torch.cat(
            (
                torch.linspace(0.05, 0.45, 16, device=vals.device, dtype=vals.dtype),
                torch.linspace(0.50, 0.98, 25, device=vals.device, dtype=vals.dtype),
            )
        )
        for ratio in ratios:
            cand_scale, cand_zp = self._scale_zp_from_minmax(base_min * ratio, base_max * ratio)
            cand_mse = (vals - self._fake_quant_grouped(vals, cand_scale, cand_zp)).pow(2).mean(dim=-1)
            improved = cand_mse < best_mse
            best_mse = torch.where(improved, cand_mse, best_mse)
            best_scale = torch.where(improved, cand_scale, best_scale)
            if best_zp is not None and cand_zp is not None:
                best_zp = torch.where(improved, cand_zp, best_zp)
        return best_scale, best_zp

    def finalize(self, attn_prefix: str) -> KVCalibResult:
        """Finalize calibrated scales, optional zero-points, and KV scheme metadata."""
        scheme_meta: dict[str, Any] = {
            "num_bits": self.cfg.bits,
            "type": self.cfg.type,
            "float_dtype": self.cfg.float_dtype if self.cfg.type == "float" else None,
            "symmetric": self.cfg.symmetric,
            "dynamic": self.is_dynamic,
            "strategy": self.cfg.strategy,
            "group_size": self.cfg.group_size,
            "block_shape": list(self.cfg.block_shape) if self.cfg.block_shape is not None else None,
            "hook_point": self.cfg.hook_point,
            "observer": self.cfg.observer,
            "percentile": self.cfg.percentile if self.cfg.observer == "percentile" else None,
            "is_mla": self.is_mla,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
        }

        if self.is_dynamic:
            return KVCalibResult(scales={}, zero_points={}, scheme_meta=scheme_meta)

        if not self._observed_any or not self._slots:
            raise RuntimeError("KVCacheCalibrator.finalize() called before observing any tensors")

        scales: dict[str, torch.Tensor] = {}
        zero_points: dict[str, torch.Tensor] = {}
        for slot_name, slot in self._slots.items():
            scale, zp = self._compute_slot_scale_zp(slot)
            scales[f"{attn_prefix}.{slot_name}_scale"] = scale
            if zp is not None:
                zero_points[f"{attn_prefix}.{slot_name}_zero_point"] = zp

        return KVCalibResult(scales=scales, zero_points=zero_points, scheme_meta=scheme_meta)
