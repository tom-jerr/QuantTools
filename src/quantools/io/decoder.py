from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import torch

from quantools.schema.types import TensorRef

# E2M1 4-bit floating point lookup table:
# sign bit (bit 3) selects +/-; magnitude bits (bits 2..0) index [0, 0.5, 1, 1.5, 2, 3, 4, 6].
_E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


@runtime_checkable
class SourceWeightDecoder(Protocol):
    def decode(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        global_scale: torch.Tensor | None,
        meta: dict,
    ) -> torch.Tensor: ...


def _apply_global_scale(tensor: torch.Tensor, global_scale: torch.Tensor | None) -> torch.Tensor:
    if global_scale is None:
        return tensor
    return tensor * global_scale.to(device=tensor.device, dtype=torch.float32)


class FloatDecoder:
    """Pass-through decoder for BF16/FP16/FP32 tensors."""

    def decode(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        global_scale: torch.Tensor | None,
        meta: dict,
    ) -> torch.Tensor:
        target_dtype: torch.dtype = meta.get("target_dtype", torch.bfloat16)
        if global_scale is not None:
            out = _apply_global_scale(weight.to(torch.float32), global_scale)
            return out.to(target_dtype)
        return weight.to(target_dtype)


class BlockFP8Decoder:
    """Pure-PyTorch SM80-compatible decoder for block-wise FP8 (`weight_scale_inv`)."""

    def __init__(self, default_block_size: tuple[int, int] = (128, 128)) -> None:
        self.default_block_size = default_block_size

    def _parse_block_size(self, meta: dict) -> tuple[int, int]:
        raw = meta.get("block_size") or meta.get("weight_block_size") or self.default_block_size
        if isinstance(raw, int):
            return (raw, raw)
        return (int(raw[0]), int(raw[1]))

    def decode(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        global_scale: torch.Tensor | None,
        meta: dict,
    ) -> torch.Tensor:
        target_dtype: torch.dtype = meta.get("target_dtype", torch.bfloat16)
        out = weight.to(torch.float32)

        if scale is not None:
            scale_f32 = scale.to(device=weight.device, dtype=torch.float32)
            if weight.ndim == 2 and scale_f32.ndim == 2:
                m, n = weight.shape
                bm, bn = self._parse_block_size(meta)
                expected_shape = (math.ceil(m / bm), math.ceil(n / bn))
                if tuple(scale_f32.shape) != expected_shape:
                    raise ValueError(
                        f"Block-FP8 scale shape {tuple(scale_f32.shape)} does not match "
                        f"expected {expected_shape} for weight shape {(m, n)} and block_size {(bm, bn)}"
                    )
                expanded_scale = (
                    scale_f32.repeat_interleave(bm, dim=0)
                    .repeat_interleave(bn, dim=1)[:m, :n]
                )
                out = out * expanded_scale
            else:
                out = out * scale_f32

        out = _apply_global_scale(out, global_scale)
        return out.to(target_dtype)


def _unpack_fp4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    if packed.dtype == torch.uint8:
        nibbles = 2
        base = packed.to(torch.int32)
    elif packed.dtype == torch.int32:
        nibbles = 8
        base = packed
    else:
        raise TypeError(f"Unsupported packed FP4 dtype: {packed.dtype}")

    shifts = torch.arange(0, nibbles * 4, 4, device=packed.device, dtype=torch.int32)
    codes = (base.unsqueeze(-1) >> shifts) & 0x0F
    return codes.reshape(*packed.shape[:-1], packed.shape[-1] * nibbles)


class FP4Decoder:
    """Pure-PyTorch SM80-compatible E2M1 FP4 decoder (nvfp4 / mxfp4 / kimi_fp4)."""

    def __init__(self, default_group_size: int = 32) -> None:
        self.default_group_size = default_group_size

    def decode(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        global_scale: torch.Tensor | None,
        meta: dict,
    ) -> torch.Tensor:
        target_dtype: torch.dtype = meta.get("target_dtype", torch.bfloat16)
        codes = _unpack_fp4_nibbles(weight)

        orig_shape = meta.get("weight_shape")
        if orig_shape is not None:
            slices = tuple(slice(0, int(dim)) for dim in orig_shape)
            codes = codes[slices]

        lut = _E2M1_LUT.to(device=weight.device)
        out = lut[codes.to(torch.long)]

        if scale is not None:
            scale_f32 = scale.to(device=weight.device, dtype=torch.float32)
            n = out.shape[-1]
            if "group_size" in meta and meta["group_size"] is not None:
                group_size = int(meta["group_size"])
            elif scale_f32.shape[-1] > 0 and n % scale_f32.shape[-1] == 0:
                group_size = n // scale_f32.shape[-1]
            else:
                group_size = self.default_group_size

            if out.ndim >= 2 and scale_f32.ndim >= 2 and scale_f32.shape[-2] != out.shape[-2]:
                m = out.shape[-2]
                bm = math.ceil(m / scale_f32.shape[-2])
                scale_f32 = scale_f32.repeat_interleave(bm, dim=-2)[..., :m, :]

            expanded_scale = scale_f32.repeat_interleave(group_size, dim=-1)[..., :n]
            out = out * expanded_scale

        out = _apply_global_scale(out, global_scale)
        return out.to(target_dtype)


class DecoderRegistry:
    """Registry mapping source weight formats to SM80-safe PyTorch decoders."""

    def __init__(self) -> None:
        float_decoder = FloatDecoder()
        fp8_decoder = BlockFP8Decoder()
        fp4_32 = FP4Decoder(default_group_size=32)
        fp4_16 = FP4Decoder(default_group_size=16)

        self._decoders: dict[str, SourceWeightDecoder] = {
            "bf16": float_decoder,
            "bfloat16": float_decoder,
            "fp16": float_decoder,
            "float16": float_decoder,
            "fp32": float_decoder,
            "float32": float_decoder,
            "block_fp8": fp8_decoder,
            "nvfp4": fp4_16,
            "mxfp4": fp4_32,
            "kimi_fp4": fp4_32,
            "fp4": fp4_32,
        }

    def register(self, name: str, decoder: SourceWeightDecoder) -> None:
        self._decoders[name] = decoder

    def get(self, name: str) -> SourceWeightDecoder:
        if name not in self._decoders:
            raise KeyError(f"No SourceWeightDecoder registered for format {name!r}")
        return self._decoders[name]

    def decode_tensor_ref(
        self,
        raw_tensors: dict[str, torch.Tensor],
        ref: TensorRef,
        target_dtype: torch.dtype = torch.bfloat16,
        meta: dict | None = None,
    ) -> torch.Tensor:
        decoder = self.get(ref.source_format)
        weight = raw_tensors[ref.key]
        scale = raw_tensors.get(ref.scale_key) if ref.scale_key is not None else None
        global_scale = (
            raw_tensors.get(ref.global_scale_key) if ref.global_scale_key is not None else None
        )
        merged_meta = dict(meta) if meta else {}
        merged_meta.setdefault("target_dtype", target_dtype)
        merged_meta.setdefault("key", ref.key)
        merged_meta.setdefault("source_format", ref.source_format)
        return decoder.decode(weight, scale, global_scale, merged_meta)
