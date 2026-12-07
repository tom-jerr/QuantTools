from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

UnitKind = Literal["embed", "decoder", "final_norm", "lm_head", "mtp"]


@dataclass
class TensorRef:
    key: str
    shard_file: str
    scale_key: str | None = None
    global_scale_key: str | None = None
    shape_key: str | None = None
    source_format: str = "bf16"


@dataclass
class LayerUnit:
    index: int
    name: str
    kind: UnitKind
    tensor_refs: dict[str, TensorRef] = field(default_factory=dict)
    moe_experts: dict[int, dict[str, TensorRef]] = field(default_factory=dict)
    tied_to: str | None = None


@dataclass
class ActivationBatch:
    hidden_states: torch.Tensor
    attention_mask: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    router_indices: dict[int, torch.Tensor] | None = None


@dataclass
class QuantizedUnitResult:
    unit_name: str
    tensors: dict[str, torch.Tensor]
    config_groups: list[dict]
    kv_scheme: dict | None = None
    online_transforms: list[dict] = field(default_factory=list)
    fused_records: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ignore_mode: str | None = None


@dataclass
class UnitMetrics:
    unit_name: str
    mu_ratio_max_mean: float
    mu_ratio_p999_mean: float
    kurtosis: float
    weight_rel_l2: float
    weight_sqnr_db: float
    output_mse: float
    output_cosine: float
    output_sqnr_db: float
    e2e_kl_div: float | None = None
    e2e_ppl_delta: float | None = None
    submodule_metrics: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    backend: str = "gloo"
    is_distributed: bool = False
