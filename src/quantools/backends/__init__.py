from __future__ import annotations

from quantools.backends.auto_round import AutoRoundBackend
from quantools.backends.llm_compressor import LLMCompressorBackend
from quantools.backends.native_gptq import NativeGPTQBackend
from quantools.backends.native_rtn import (
    NativeRTNBackend,
    calibrate_activation_scale,
    fake_quantize_tensor,
    quantize_linear_weight,
)
from quantools.backends.registry import DEFAULT_REGISTRY, BackendRegistry, LayerQuantBackend

__all__ = [
    "AutoRoundBackend",
    "BackendRegistry",
    "DEFAULT_REGISTRY",
    "LLMCompressorBackend",
    "LayerQuantBackend",
    "NativeGPTQBackend",
    "NativeRTNBackend",
    "calibrate_activation_scale",
    "fake_quantize_tensor",
    "quantize_linear_weight",
]
