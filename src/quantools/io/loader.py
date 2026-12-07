from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from quantools.io.decoder import DecoderRegistry
from quantools.schema.types import DistContext, LayerUnit, TensorRef
from quantools.topology.adapter import ModelTopology


def _load_model_meta(model_dir: Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return {}
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config") or {}
    meta: dict[str, Any] = {}
    if "weight_block_size" in qcfg:
        meta["block_size"] = qcfg["weight_block_size"]
    if "group_size" in qcfg:
        meta["group_size"] = qcfg["group_size"]
    return meta


def _load_key_shard_map(model_dir: Path, topology: ModelTopology) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return dict(data["weight_map"])

    key_map: dict[str, str] = {}
    for unit in topology.units:
        for ref in unit.tensor_refs.values():
            key_map[ref.key] = ref.shard_file
        for exp_refs in unit.moe_experts.values():
            for ref in exp_refs.values():
                key_map[ref.key] = ref.shard_file
    for ref in topology.mtp_refs.values():
        key_map[ref.key] = ref.shard_file
    return key_map


def _ref_keys(refs: Iterable[TensorRef], decode: bool) -> list[str]:
    keys: list[str] = []
    for ref in refs:
        if decode:
            out_key = (
                f"{ref.key[:-len('.weight_packed')]}.weight"
                if ref.key.endswith(".weight_packed")
                else ref.key
            )
            keys.append(out_key)
        else:
            keys.append(ref.key)
            if ref.scale_key is not None:
                keys.append(ref.scale_key)
            if ref.global_scale_key is not None:
                keys.append(ref.global_scale_key)
            if ref.shape_key is not None:
                keys.append(ref.shape_key)
    return keys


class LazyShardLoader:
    """Lazy per-unit safetensors reader with on-demand source decoding."""

    def __init__(
        self,
        model_dir: Path,
        topology: ModelTopology,
        decoder_registry: DecoderRegistry | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.topology = topology
        self.decoder_registry = decoder_registry or DecoderRegistry()
        self._meta = _load_model_meta(self.model_dir)
        self._key_shard_map = _load_key_shard_map(self.model_dir, self.topology)

    def _resolve_shard(self, key: str, fallback_shard: str) -> str:
        if key in self._key_shard_map:
            return self._key_shard_map[key]
        # Populate map from shard headers once if an auxiliary key was not in index.json
        for shard_path in sorted(self.model_dir.glob("*.safetensors")):
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    self._key_shard_map.setdefault(k, shard_path.name)
        return self._key_shard_map.get(key, fallback_shard)

    def load_raw_tensors(self, refs: list[TensorRef]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = {}
        for ref in refs:
            for key in (ref.key, ref.scale_key, ref.global_scale_key, ref.shape_key):
                if key is None:
                    continue
                shard = ref.shard_file if key == ref.key else self._resolve_shard(key, ref.shard_file)
                bucket = by_shard.setdefault(shard, [])
                if key not in bucket:
                    bucket.append(key)

        loaded: dict[str, torch.Tensor] = {}
        for shard_file, keys in by_shard.items():
            with safe_open(self.model_dir / shard_file, framework="pt", device="cpu") as f:
                for key in keys:
                    loaded[key] = f.get_tensor(key)
        return loaded

    def load_unit_tensors(
        self,
        unit: LayerUnit,
        expert_ids: list[int] | None = None,
        decode: bool = True,
        device: torch.device = torch.device("cpu"),
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        refs = list(unit.tensor_refs.values())
        if unit.moe_experts:
            selected_ids = sorted(unit.moe_experts.keys()) if expert_ids is None else expert_ids
            for eid in selected_ids:
                if eid not in unit.moe_experts:
                    raise KeyError(f"Expert {eid} not found in unit {unit.name}")
                refs.extend(unit.moe_experts[eid].values())

        if not refs:
            return {}

        raw = self.load_raw_tensors(refs)
        if not decode:
            return {
                k: (v.to(device) if v.device != device else v)
                for k, v in raw.items()
            }

        decoded: dict[str, torch.Tensor] = {}
        for ref in refs:
            ref_meta = dict(self._meta)
            if ref.shape_key is not None and ref.shape_key in raw:
                ref_meta["weight_shape"] = tuple(int(d) for d in raw[ref.shape_key].tolist())
            tensor = self.decoder_registry.decode_tensor_ref(
                raw, ref, target_dtype=target_dtype, meta=ref_meta
            )
            out_key = (
                f"{ref.key[:-len('.weight_packed')]}.weight"
                if ref.key.endswith(".weight_packed")
                else ref.key
            )
            decoded[out_key] = tensor.to(device) if tensor.device != device else tensor
        return decoded


def _as_byte_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def _dtype_itemsize(dtype: torch.dtype) -> int:
    return torch.empty(0, dtype=dtype).element_size()


def _tensor_specs(tensors: dict[str, torch.Tensor]) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    return [(k, tuple(t.shape), t.dtype) for k, t in tensors.items()]


def _bcast_tensor_bytes(
    tensor: torch.Tensor | None,
    src: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    nbytes = math.prod(shape) * _dtype_itemsize(dtype)
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device=device)
    if tensor is not None:
        buf = _as_byte_view(tensor.to(device))
        dist.broadcast(buf, src=src)
        return tensor
    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    dist.broadcast(buf, src=src)
    return buf.view(dtype).reshape(shape)


def _send_tensor_bytes(tensor: torch.Tensor, dst: int, device: torch.device) -> None:
    if tensor.numel() > 0:
        dist.send(_as_byte_view(tensor.to(device)), dst=dst)


def _recv_tensor_bytes(
    src: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    nbytes = math.prod(shape) * _dtype_itemsize(dtype)
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device=device)
    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    dist.recv(buf, src=src)
    return buf.view(dtype).reshape(shape)


def _save_cpu_safetensors(tensors: dict[str, torch.Tensor], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    save_file(cpu_tensors, out_path)
    return out_path


def _sanitize_unit_name(unit_name: str) -> str:
    return unit_name.replace("/", "_").replace("\\", "_")


class StorageTransport:
    """Storage-agnostic unit tensor scatter and shard gather transport."""

    def __init__(
        self,
        mode: Literal["shared_posix", "rank0_scatter_gather"],
        dist_ctx: DistContext,
    ) -> None:
        if mode not in ("shared_posix", "rank0_scatter_gather"):
            raise ValueError(f"Unsupported storage mode: {mode!r}")
        self.mode = mode
        self.dist_ctx = dist_ctx

    def fetch_unit_weights(
        self,
        loader: LazyShardLoader | None,
        unit: LayerUnit,
        assigned_experts: list[int] | None,
        decode: bool = True,
    ) -> dict[str, torch.Tensor]:
        if self.mode == "shared_posix" or not self.dist_ctx.is_distributed or self.dist_ctx.world_size == 1:
            if loader is None:
                raise ValueError("LazyShardLoader is required when reading directly on this rank")
            return loader.load_unit_tensors(
                unit,
                expert_ids=assigned_experts,
                decode=decode,
                device=self.dist_ctx.device,
            )

        rank = self.dist_ctx.rank
        world_size = self.dist_ctx.world_size
        device = self.dist_ctx.device

        all_assigned: list[list[int] | None] = [None] * world_size
        dist.all_gather_object(all_assigned, assigned_experts)

        dense_tensors: dict[str, torch.Tensor] = {}
        expert_payloads: list[dict[str, torch.Tensor]] = [{} for _ in range(world_size)]

        if rank == 0:
            if loader is None:
                raise ValueError("Rank 0 requires a LazyShardLoader in rank0_scatter_gather mode")
            if unit.moe_experts:
                if any(exps is None for exps in all_assigned):
                    union_experts = sorted(unit.moe_experts.keys())
                else:
                    union_experts = sorted({eid for exps in all_assigned if exps for eid in exps})
            else:
                union_experts = []

            all_loaded = loader.load_unit_tensors(
                unit, expert_ids=union_experts, decode=decode, device=device
            )
            dense_keys = _ref_keys(unit.tensor_refs.values(), decode=decode)
            dense_tensors = {k: all_loaded[k] for k in dense_keys if k in all_loaded}

            if unit.moe_experts:
                for r in range(world_size):
                    r_eids = sorted(unit.moe_experts.keys()) if all_assigned[r] is None else all_assigned[r]
                    r_refs = [
                        ref
                        for eid in (r_eids or [])
                        if eid in unit.moe_experts
                        for ref in unit.moe_experts[eid].values()
                    ]
                    r_keys = _ref_keys(r_refs, decode=decode)
                    expert_payloads[r] = {k: all_loaded[k] for k in r_keys if k in all_loaded}

        # Broadcast dense tensors from rank 0 to all ranks
        dense_meta_box: list[Any] = [_tensor_specs(dense_tensors) if rank == 0 else None]
        dist.broadcast_object_list(dense_meta_box, src=0)
        dense_meta: list[tuple[str, tuple[int, ...], torch.dtype]] = dense_meta_box[0]

        result: dict[str, torch.Tensor] = {
            k: _bcast_tensor_bytes(
                dense_tensors[k] if rank == 0 else None, src=0, shape=shape, dtype=dtype, device=device
            )
            for k, shape, dtype in dense_meta
        }

        # Point-to-point scatter expert slices from rank 0 to each rank
        local_exp_meta_box: list[Any] = [None]
        scatter_metas = [_tensor_specs(expert_payloads[r]) for r in range(world_size)] if rank == 0 else None
        dist.scatter_object_list(local_exp_meta_box, scatter_metas, src=0)
        local_exp_meta: list[tuple[str, tuple[int, ...], torch.dtype]] = local_exp_meta_box[0]

        if rank == 0:
            result.update(expert_payloads[0])
            for r in range(1, world_size):
                for tensor in expert_payloads[r].values():
                    _send_tensor_bytes(tensor, dst=r, device=device)
        else:
            for k, shape, dtype in local_exp_meta:
                result[k] = _recv_tensor_bytes(src=0, shape=shape, dtype=dtype, device=device)

        return result

    def gather_unit_shards(
        self,
        local_tensors: dict[str, torch.Tensor],
        output_dir: Path,
        unit_name: str,
    ) -> Path | None:
        safe_name = _sanitize_unit_name(unit_name)
        if self.mode == "shared_posix":
            suffix = (
                f".rank{self.dist_ctx.rank}"
                if self.dist_ctx.is_distributed and self.dist_ctx.world_size > 1
                else ""
            )
            return _save_cpu_safetensors(local_tensors, output_dir / f"{safe_name}{suffix}.safetensors")

        if not self.dist_ctx.is_distributed or self.dist_ctx.world_size == 1:
            return _save_cpu_safetensors(local_tensors, output_dir / f"{safe_name}.safetensors")

        rank = self.dist_ctx.rank
        world_size = self.dist_ctx.world_size
        device = self.dist_ctx.device

        all_specs: list[list[tuple[str, tuple[int, ...], torch.dtype]] | None] = [None] * world_size
        dist.all_gather_object(all_specs, _tensor_specs(local_tensors))

        # Deduplicate deterministically across ranks so rank > 0 only transmits keys rank 0 lacks
        seen_keys = {k for k, _, _ in (all_specs[0] or [])}
        per_rank_unique: dict[int, list[tuple[str, tuple[int, ...], torch.dtype]]] = {}
        for r in range(1, world_size):
            unique_r = []
            for spec in all_specs[r] or []:
                if spec[0] not in seen_keys:
                    unique_r.append(spec)
                    seen_keys.add(spec[0])
            per_rank_unique[r] = unique_r

        if rank == 0:
            merged: dict[str, torch.Tensor] = dict(local_tensors)
            for r in range(1, world_size):
                for k, shape, dtype in per_rank_unique[r]:
                    merged[k] = _recv_tensor_bytes(src=r, shape=shape, dtype=dtype, device=device)
            return _save_cpu_safetensors(merged, output_dir / f"{safe_name}.safetensors")

        for k, _, _ in per_rank_unique[rank]:
            _send_tensor_bytes(local_tensors[k], dst=0, device=device)
        return None
