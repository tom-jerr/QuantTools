from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

from quantools.schema.recipe import QuantScheme, Recipe
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult
from quantools.topology.adapter import ModelTopology


@runtime_checkable
class FakeQuantModule(Protocol):
    """Phase 2 STE fake-quantization module contract sharing QuanTools QuantScheme."""

    scheme: QuantScheme

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

    def fake_quantize_weight(self, weight: torch.Tensor) -> torch.Tensor: ...

    def freeze_quantized_tensors(self, module_prefix: str) -> dict[str, torch.Tensor]: ...


@runtime_checkable
class QATExecutor(Protocol):
    """Phase 2 QAT executor contract (Block-QAT / FSDP2 Global QAT) emitting QuantizedUnitResult."""

    name: str

    def prepare_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        recipe: Recipe,
        dist_ctx: DistContext | None = None,
    ) -> dict[str, FakeQuantModule]: ...

    def train_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        recipe: Recipe,
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult: ...

    def run_qat(
        self,
        recipe: Recipe,
        topology: ModelTopology,
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> dict[str, QuantizedUnitResult]: ...


__all__ = ["FakeQuantModule", "QATExecutor"]
