from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import math
from typing import Any, Callable, Literal

import torch
import torch.distributed as dist

from quantools.distributed.cache import ActivationCache
from quantools.io.loader import LazyShardLoader, StorageTransport
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit
from quantools.telemetry.profiler import StageProfiler
from quantools.topology.adapter import ModelTopology


def partition_experts(
    num_experts: int,
    world_size: int,
    rank: int,
    token_counts: list[int] | None = None,
) -> list[int]:
    """Partition expert IDs across ranks using LPT load balancing or modulo fallback."""
    if num_experts < 0:
        raise ValueError(f"num_experts must be non-negative, got {num_experts}")
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank {rank} out of bounds for world_size {world_size}")
    if num_experts == 0:
        return []
    if world_size == 1:
        return list(range(num_experts))

    if token_counts is None:
        return [eid for eid in range(num_experts) if eid % world_size == rank]

    if len(token_counts) != num_experts:
        raise ValueError(
            f"token_counts length ({len(token_counts)}) must match num_experts ({num_experts})"
        )

    loads = [0] * world_size
    bins: list[list[int]] = [[] for _ in range(world_size)]
    # Greedy LPT bin-packing minimizes load skew while keeping per-rank expert counts balanced.
    for eid in sorted(range(num_experts), key=lambda i: (-token_counts[i], i)):
        target_rank = min(range(world_size), key=lambda r: (loads[r], len(bins[r]), r))
        loads[target_rank] += token_counts[eid]
        bins[target_rank].append(eid)
    return bins[rank]


def partition_layers(unit_names: list[str], world_size: int, rank: int) -> list[str]:
    """Split unit_names into contiguous balanced slices across ranks."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank {rank} out of bounds for world_size {world_size}")
    n = len(unit_names)
    q, rem = divmod(n, world_size)
    start = rank * q + min(rank, rem)
    end = start + q + (1 if rank < rem else 0)
    return list(unit_names[start:end])


def _send_tensor(tensor: torch.Tensor, dst: int, device: torch.device) -> None:
    if tensor.numel() > 0:
        dist.send(tensor.to(device).contiguous().reshape(-1).view(torch.uint8), dst=dst)


def _recv_tensor(
    src: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    numel = math.prod(shape)
    if numel == 0:
        return torch.empty(shape, dtype=dtype, device=device)
    itemsize = torch.empty(0, dtype=dtype).element_size()
    buf = torch.empty(numel * itemsize, dtype=torch.uint8, device=device)
    dist.recv(buf, src=src)
    return buf.view(dtype).reshape(shape)


def _send_tensor_dict(tensors: dict[str, torch.Tensor], dst: int, device: torch.device) -> None:
    specs = [(k, tuple(t.shape), t.dtype) for k, t in tensors.items()]
    dist.send_object_list([specs], dst=dst, device=device)
    for k, _, _ in specs:
        _send_tensor(tensors[k], dst=dst, device=device)


def _recv_tensor_dict(src: int, device: torch.device) -> dict[str, torch.Tensor]:
    box: list[Any] = [None]
    dist.recv_object_list(box, src=src, device=device)
    specs: list[tuple[str, tuple[int, ...], torch.dtype]] = box[0]
    return {k: _recv_tensor(src=src, shape=shape, dtype=dtype, device=device) for k, shape, dtype in specs}


def _send_activation_batch(batch: ActivationBatch, dst: int, device: torch.device) -> None:
    meta = {
        "hidden": (tuple(batch.hidden_states.shape), batch.hidden_states.dtype),
        "mask": (
            (tuple(batch.attention_mask.shape), batch.attention_mask.dtype)
            if batch.attention_mask is not None
            else None
        ),
        "pos": (
            (tuple(batch.position_ids.shape), batch.position_ids.dtype)
            if batch.position_ids is not None
            else None
        ),
        "router": (
            [(k, tuple(v.shape), v.dtype) for k, v in sorted(batch.router_indices.items())]
            if batch.router_indices is not None
            else None
        ),
    }
    dist.send_object_list([meta], dst=dst, device=device)
    _send_tensor(batch.hidden_states, dst=dst, device=device)
    if batch.attention_mask is not None:
        _send_tensor(batch.attention_mask, dst=dst, device=device)
    if batch.position_ids is not None:
        _send_tensor(batch.position_ids, dst=dst, device=device)
    if batch.router_indices is not None:
        for k in sorted(batch.router_indices.keys()):
            _send_tensor(batch.router_indices[k], dst=dst, device=device)


def _recv_activation_batch(src: int, device: torch.device) -> ActivationBatch:
    box: list[Any] = [None]
    dist.recv_object_list(box, src=src, device=device)
    meta: dict[str, Any] = box[0]
    h_shape, h_dtype = meta["hidden"]
    hidden = _recv_tensor(src=src, shape=h_shape, dtype=h_dtype, device=device)
    mask = (
        _recv_tensor(src=src, shape=meta["mask"][0], dtype=meta["mask"][1], device=device)
        if meta["mask"] is not None
        else None
    )
    pos = (
        _recv_tensor(src=src, shape=meta["pos"][0], dtype=meta["pos"][1], device=device)
        if meta["pos"] is not None
        else None
    )
    router: dict[int, torch.Tensor] | None = None
    if meta["router"] is not None:
        router = {
            k: _recv_tensor(src=src, shape=shape, dtype=dtype, device=device)
            for k, shape, dtype in meta["router"]
        }
    return ActivationBatch(
        hidden_states=hidden,
        attention_mask=mask,
        position_ids=pos,
        router_indices=router,
    )


class LayerStreamingEngine:
    """Streams model units one at a time with optional prefetch, EP, PP, and layer parallelism."""

    def __init__(
        self,
        topology: ModelTopology,
        transport: StorageTransport,
        cache: ActivationCache,
        profiler: StageProfiler,
        dist_ctx: DistContext,
        forward_mode: Literal["layer_stream", "pp"] = "layer_stream",
    ) -> None:
        if forward_mode not in ("layer_stream", "pp"):
            raise ValueError(f"Unsupported forward_mode: {forward_mode!r}")
        self.topology = topology
        self.transport = transport
        self.cache = cache
        self.profiler = profiler
        self.dist_ctx = dist_ctx
        self.forward_mode = forward_mode
        self._unit_by_name = {u.name: u for u in topology.units}

    def _can_bg_prefetch(self, prefetch: bool, direct_load: bool = False) -> bool:
        if not prefetch:
            return False
        if direct_load:
            return True
        # Never overlap background torch.distributed collectives with main-thread compute/collectives.
        if (
            self.dist_ctx.is_distributed
            and self.dist_ctx.world_size > 1
            and self.transport.mode == "rank0_scatter_gather"
        ):
            return False
        return True

    def _assigned_experts_for(
        self,
        unit: LayerUnit,
        split_experts: bool,
        expert_token_counts: dict[str, list[int]] | None = None,
    ) -> list[int] | None:
        if not unit.moe_experts or not split_experts:
            return None
        if not self.dist_ctx.is_distributed or self.dist_ctx.world_size == 1:
            return None
        expert_ids = sorted(unit.moe_experts.keys())
        counts = expert_token_counts.get(unit.name) if expert_token_counts else None
        local_positions = partition_experts(
            len(expert_ids), self.dist_ctx.world_size, self.dist_ctx.rank, token_counts=counts
        )
        return [expert_ids[idx] for idx in local_positions]

    def _fetch_host_or_device(
        self,
        loader: LazyShardLoader | None,
        unit: LayerUnit,
        assigned_experts: list[int] | None,
        for_prefetch: bool,
        direct_load: bool = False,
    ) -> dict[str, torch.Tensor]:
        with self.profiler.record(unit.name, "io_decode"):
            if direct_load:
                if loader is None:
                    raise ValueError("LazyShardLoader is required when loading directly on this rank")
                target_dev = (
                    torch.device("cpu")
                    if (for_prefetch and self.dist_ctx.device.type == "cuda")
                    else self.dist_ctx.device
                )
                tensors = loader.load_unit_tensors(
                    unit, expert_ids=assigned_experts, decode=True, device=target_dev
                )
                if for_prefetch and self.dist_ctx.device.type == "cuda":
                    return {k: v.pin_memory() for k, v in tensors.items()}
                return tensors
            if for_prefetch and self.dist_ctx.device.type == "cuda" and loader is not None:
                tensors = loader.load_unit_tensors(
                    unit, expert_ids=assigned_experts, decode=True, device=torch.device("cpu")
                )
                return {k: v.pin_memory() for k, v in tensors.items()}
            return self.transport.fetch_unit_weights(
                loader, unit, assigned_experts=assigned_experts, decode=True
            )

    def _move_weights_to_device(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = self.dist_ctx.device
        if device.type != "cuda":
            return weights
        return {
            k: (v.to(device, non_blocking=True) if v.device != device else v)
            for k, v in weights.items()
        }

    def _iter_fetched_units(
        self,
        loader: LazyShardLoader | None,
        units: list[LayerUnit],
        split_experts: bool,
        prefetch: bool,
        expert_token_counts: dict[str, list[int]] | None = None,
        direct_load: bool = False,
    ):
        if not units:
            return

        use_bg = self._can_bg_prefetch(prefetch, direct_load=direct_load) and len(units) > 1
        if not use_bg:
            for unit in units:
                assigned = self._assigned_experts_for(unit, split_experts, expert_token_counts)
                weights = self._fetch_host_or_device(
                    loader, unit, assigned, for_prefetch=False, direct_load=direct_load
                )
                yield unit, weights
                weights.clear()
                del weights
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            first_unit = units[0]
            first_assigned = self._assigned_experts_for(first_unit, split_experts, expert_token_counts)
            pending: Future[dict[str, torch.Tensor]] | None = pool.submit(
                self._fetch_host_or_device, loader, first_unit, first_assigned, True, direct_load
            )
            for idx, unit in enumerate(units):
                assert pending is not None
                host_or_dev_weights = pending.result()
                pending = None
                if idx + 1 < len(units):
                    nxt = units[idx + 1]
                    nxt_assigned = self._assigned_experts_for(nxt, split_experts, expert_token_counts)
                    pending = pool.submit(
                        self._fetch_host_or_device, loader, nxt, nxt_assigned, True, direct_load
                    )
                weights = self._move_weights_to_device(host_or_dev_weights)
                if weights is not host_or_dev_weights:
                    host_or_dev_weights.clear()
                del host_or_dev_weights
                yield unit, weights
                weights.clear()
                del weights

    def _resolve_unit_input(
        self,
        unit_name: str,
        current_batch: ActivationBatch,
        error_propagation: bool,
        has_propagated: bool,
    ) -> ActivationBatch:
        device = self.dist_ctx.device
        if not error_propagation:
            return self.cache.get(unit_name, device) if unit_name in self.cache else current_batch
        unit_input = (
            self.cache.get(unit_name, device)
            if (not has_propagated and unit_name in self.cache)
            else current_batch
        )
        if unit_name not in self.cache:
            self.cache.put(unit_name, unit_input)
        return unit_input

    def _run_sequence(
        self,
        loader: LazyShardLoader | None,
        units: list[LayerUnit],
        initial_batch: ActivationBatch,
        unit_fn: Callable[[LayerUnit, dict[str, torch.Tensor], ActivationBatch], tuple[ActivationBatch, Any]],
        error_propagation: bool,
        split_experts: bool,
        prefetch: bool,
        expert_token_counts: dict[str, list[int]] | None = None,
        direct_load: bool = False,
    ) -> tuple[ActivationBatch, dict[str, Any]]:
        results: dict[str, Any] = {}
        current_batch = initial_batch
        has_propagated = False

        for unit, weights in self._iter_fetched_units(
            loader,
            units,
            split_experts=split_experts,
            prefetch=prefetch,
            expert_token_counts=expert_token_counts,
            direct_load=direct_load,
        ):
            unit_input = self._resolve_unit_input(
                unit.name, current_batch, error_propagation=error_propagation, has_propagated=has_propagated
            )

            with self.profiler.record(unit.name, "compute"):
                out_batch, unit_res = unit_fn(unit, weights, unit_input)

            results[unit.name] = unit_res
            current_batch = out_batch
            has_propagated = True

        return current_batch, results

    def _run_pp_distributed(
        self,
        loader: LazyShardLoader | None,
        calib_tokens: torch.Tensor,
        unit_fn: Callable[[LayerUnit, dict[str, torch.Tensor], ActivationBatch], tuple[ActivationBatch, Any]],
        error_propagation: bool,
        selected_units: set[str] | None,
        prefetch: bool,
    ) -> dict[str, Any]:
        world_size = self.dist_ctx.world_size
        rank = self.dist_ctx.rank
        device = self.dist_ctx.device

        all_names = [u.name for u in self.topology.units]
        stage_names_by_rank = [partition_layers(all_names, world_size, r) for r in range(world_size)]
        active_ranks = [r for r, names in enumerate(stage_names_by_rank) if names]

        local_results: dict[str, Any] = {}
        if rank in active_ranks:
            pos = active_ranks.index(rank)
            stage_all_names = set(stage_names_by_rank[rank])
            stage_units = [
                u
                for u in self.topology.units
                if u.name in stage_all_names and (selected_units is None or u.name in selected_units)
            ]
            comm_unit_name = stage_names_by_rank[rank][0]

            if pos == 0:
                current_batch = ActivationBatch(hidden_states=calib_tokens.to(device))
            else:
                with self.profiler.record(comm_unit_name, "comm"):
                    current_batch = _recv_activation_batch(src=active_ranks[pos - 1], device=device)

            if self.transport.mode == "shared_posix":
                current_batch, local_results = self._run_sequence(
                    loader,
                    stage_units,
                    current_batch,
                    unit_fn,
                    error_propagation=error_propagation,
                    split_experts=False,
                    prefetch=prefetch,
                )
            else:
                # In rank0_scatter_gather PP, rank 0 loads stage 0 directly (no global collectives)
                # and executes stage 0 first, then feeds weights to stages > 0.
                if rank == 0:
                    if loader is None:
                        raise ValueError("Rank 0 requires a LazyShardLoader in rank0_scatter_gather mode")
                    current_batch, local_results = self._run_sequence(
                        loader,
                        stage_units,
                        current_batch,
                        unit_fn,
                        error_propagation=error_propagation,
                        split_experts=False,
                        prefetch=prefetch,
                        direct_load=True,
                    )
                else:
                    has_propagated = False
                    for unit in stage_units:
                        with self.profiler.record(unit.name, "comm"):
                            weights = _recv_tensor_dict(src=0, device=device)
                        unit_input = self._resolve_unit_input(
                            unit.name,
                            current_batch,
                            error_propagation=error_propagation,
                            has_propagated=has_propagated,
                        )
                        with self.profiler.record(unit.name, "compute"):
                            out_batch, unit_res = unit_fn(unit, weights, unit_input)
                        local_results[unit.name] = unit_res
                        current_batch = out_batch
                        has_propagated = True
                        weights.clear()
                        del weights

            if pos + 1 < len(active_ranks):
                send_unit_name = stage_names_by_rank[rank][-1]
                with self.profiler.record(send_unit_name, "comm"):
                    _send_activation_batch(current_batch, dst=active_ranks[pos + 1], device=device)

        if self.transport.mode == "rank0_scatter_gather" and rank == 0:
            if loader is None:
                raise ValueError("Rank 0 requires a LazyShardLoader in rank0_scatter_gather mode")
            for other_r in active_ranks[1:]:
                other_names = set(stage_names_by_rank[other_r])
                other_units = [
                    u
                    for u in self.topology.units
                    if u.name in other_names and (selected_units is None or u.name in selected_units)
                ]
                for unit in other_units:
                    with self.profiler.record(unit.name, "io_decode"):
                        weights = loader.load_unit_tensors(unit, expert_ids=None, decode=True, device=device)
                    with self.profiler.record(unit.name, "comm"):
                        _send_tensor_dict(weights, dst=other_r, device=device)
                    weights.clear()
                    del weights

        gathered: list[dict[str, Any] | None] = [None] * world_size
        comm_tag = stage_names_by_rank[rank][-1] if stage_names_by_rank[rank] else all_names[0]
        with self.profiler.record(comm_tag, "comm"):
            dist.all_gather_object(gathered, local_results)
        merged: dict[str, Any] = {}
        for part in gathered:
            if part:
                merged.update(part)
        return merged

    def run_streaming_pass(
        self,
        loader: LazyShardLoader | None,
        calib_tokens: torch.Tensor,
        unit_fn: Callable[[LayerUnit, dict[str, Tensor], ActivationBatch], tuple[ActivationBatch, Any]],
        error_propagation: bool = True,
        selected_units: set[str] | None = None,
        prefetch: bool = True,
        expert_token_counts: dict[str, list[int]] | None = None,
    ) -> dict[str, Any]:
        """Execute a sequential layer-streaming or pipeline-parallel pass across selected units."""
        if self.forward_mode == "pp" and self.dist_ctx.is_distributed and self.dist_ctx.world_size > 1:
            return self._run_pp_distributed(
                loader=loader,
                calib_tokens=calib_tokens,
                unit_fn=unit_fn,
                error_propagation=error_propagation,
                selected_units=selected_units,
                prefetch=prefetch,
            )

        active_units = [
            u
            for u in self.topology.units
            if selected_units is None or u.name in selected_units
        ]
        initial_batch = ActivationBatch(hidden_states=calib_tokens.to(self.dist_ctx.device))
        _, results = self._run_sequence(
            loader=loader,
            units=active_units,
            initial_batch=initial_batch,
            unit_fn=unit_fn,
            error_propagation=error_propagation,
            split_experts=True,
            prefetch=prefetch,
            expert_token_counts=expert_token_counts,
        )
        return results

    def _sync_missing_cached_batches(self, unit_names: list[str], my_names: list[str]) -> None:
        device = self.dist_ctx.device
        if not self.dist_ctx.is_distributed or self.dist_ctx.world_size == 1:
            for name in my_names:
                if name not in self.cache:
                    raise KeyError(f"Cached activation not found for unit {name!r}")
            return

        rank = self.dist_ctx.rank
        world_size = self.dist_ctx.world_size
        local_have = [name for name in unit_names if name in self.cache]
        all_have: list[list[str] | None] = [None] * world_size
        with self.profiler.record(my_names[0] if my_names else unit_names[0], "comm"):
            dist.all_gather_object(all_have, local_have)

        owner_map: dict[str, int] = {}
        for r, names in enumerate(all_have):
            for name in names or []:
                owner_map.setdefault(name, r)

        all_assigned = [partition_layers(unit_names, world_size, r) for r in range(world_size)]

        for r in range(world_size):
            for name in all_assigned[r]:
                if name in (all_have[r] or []):
                    continue
                if name not in owner_map:
                    raise KeyError(f"Cached activation not found for unit {name!r}")
                src_rank = owner_map[name]
                if rank == src_rank:
                    batch = self.cache.get(name, device)
                    with self.profiler.record(name, "comm"):
                        _send_activation_batch(batch, dst=r, device=device)
                    del batch
                elif rank == r:
                    with self.profiler.record(name, "comm"):
                        recv_batch = _recv_activation_batch(src=src_rank, device=device)
                    self.cache.put(name, recv_batch)
                    del recv_batch

    def run_layer_parallel(
        self,
        loader: LazyShardLoader | None,
        unit_names: list[str],
        worker_fn: Callable[[LayerUnit, dict[str, torch.Tensor], ActivationBatch], Any],
        prefetch: bool = True,
    ) -> dict[str, Any]:
        """Partition unit_names across ranks, execute worker_fn on cached inputs, and gather results."""
        for name in unit_names:
            if name not in self._unit_by_name:
                raise KeyError(f"Unknown LayerUnit {name!r}")
        if not unit_names:
            return {}

        rank = self.dist_ctx.rank
        world_size = self.dist_ctx.world_size
        device = self.dist_ctx.device
        my_names = partition_layers(unit_names, world_size, rank)
        my_units = [self._unit_by_name[name] for name in my_names]
        self._sync_missing_cached_batches(unit_names, my_names)

        local_results: dict[str, Any] = {}
        if (
            not self.dist_ctx.is_distributed
            or world_size == 1
            or self.transport.mode == "shared_posix"
        ):
            for unit, weights in self._iter_fetched_units(
                loader, my_units, split_experts=False, prefetch=prefetch
            ):
                batch = self.cache.get(unit.name, device)
                with self.profiler.record(unit.name, "compute"):
                    local_results[unit.name] = worker_fn(unit, weights, batch)
                del batch
        else:
            if rank == 0 and loader is None:
                raise ValueError("Rank 0 requires a LazyShardLoader in rank0_scatter_gather mode")
            rank_assignments = [partition_layers(unit_names, world_size, r) for r in range(world_size)]
            max_steps = max((len(x) for x in rank_assignments), default=0)

            for step in range(max_steps):
                my_weights: dict[str, torch.Tensor] | None = None
                my_unit: LayerUnit | None = None

                if rank == 0:
                    for r in range(1, world_size):
                        if step < len(rank_assignments[r]):
                            uname = rank_assignments[r][step]
                            target_unit = self._unit_by_name[uname]
                            with self.profiler.record(uname, "io_decode"):
                                assert loader is not None
                                w = loader.load_unit_tensors(
                                    target_unit, expert_ids=None, decode=True, device=device
                                )
                            with self.profiler.record(uname, "comm"):
                                _send_tensor_dict(w, dst=r, device=device)
                            w.clear()
                            del w
                    if step < len(rank_assignments[0]):
                        uname0 = rank_assignments[0][step]
                        my_unit = self._unit_by_name[uname0]
                        with self.profiler.record(uname0, "io_decode"):
                            assert loader is not None
                            my_weights = loader.load_unit_tensors(
                                my_unit, expert_ids=None, decode=True, device=device
                            )
                elif step < len(rank_assignments[rank]):
                    uname = rank_assignments[rank][step]
                    my_unit = self._unit_by_name[uname]
                    with self.profiler.record(uname, "comm"):
                        my_weights = _recv_tensor_dict(src=0, device=device)

                if my_unit is not None and my_weights is not None:
                    batch = self.cache.get(my_unit.name, device)
                    with self.profiler.record(my_unit.name, "compute"):
                        local_results[my_unit.name] = worker_fn(my_unit, my_weights, batch)
                    del batch
                    my_weights.clear()
                    del my_weights

        if self.dist_ctx.is_distributed and world_size > 1:
            gathered: list[dict[str, Any] | None] = [None] * world_size
            comm_tag = my_names[-1] if my_names else unit_names[0]
            with self.profiler.record(comm_tag, "comm"):
                dist.all_gather_object(gathered, local_results)
            merged: dict[str, Any] = {}
            for part in gathered:
                if part:
                    merged.update(part)
            return merged

        return local_results
