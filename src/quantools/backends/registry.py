from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import torch

from quantools.backends.auto_round import AutoRoundBackend
from quantools.backends.llm_compressor import LLMCompressorBackend
from quantools.backends.native_gptq import NativeGPTQBackend
from quantools.backends.native_rtn import NativeRTNBackend
from quantools.schema.recipe import QuantScheme, ResolvedModuleConfig
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult


@runtime_checkable
class LayerQuantBackend(Protocol):
    name: str

    def quantize_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult: ...


BackendEntry = type[LayerQuantBackend] | Callable[[], LayerQuantBackend] | LayerQuantBackend


class BackendRegistry:
    """Registry mapping backend names from recipe.yaml to LayerQuantBackend implementations."""

    def __init__(self, register_defaults: bool = True) -> None:
        self._backends: dict[str, BackendEntry] = {}
        if register_defaults:
            self.register("native_rtn", NativeRTNBackend)
            self.register("native_gptq", NativeGPTQBackend)
            self.register("llm_compressor", LLMCompressorBackend)
            self.register("auto_round", AutoRoundBackend)

    def register(self, name: str, backend_cls: BackendEntry) -> None:
        if not name:
            raise ValueError("Backend name must be non-empty")
        self._backends[name] = backend_cls

    def get(self, name: str) -> LayerQuantBackend:
        if name not in self._backends:
            available = ", ".join(sorted(self._backends))
            raise KeyError(f"Unknown quantization backend {name!r}; registered: [{available}]")
        entry = self._backends[name]
        if isinstance(entry, LayerQuantBackend) and not isinstance(entry, type):
            return entry
        return entry()  # type: ignore[operator]

    def resolve(self, scheme_or_cfg: QuantScheme | ResolvedModuleConfig) -> LayerQuantBackend:
        scheme = scheme_or_cfg.scheme if isinstance(scheme_or_cfg, ResolvedModuleConfig) else scheme_or_cfg
        return self.get(scheme.backend)

    def list_backends(self) -> list[str]:
        return sorted(self._backends.keys())


DEFAULT_REGISTRY = BackendRegistry()
