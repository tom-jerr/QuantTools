from __future__ import annotations

from datetime import timedelta
import json
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from quantools.distributed import (
    ActivationCache,
    LayerStreamingEngine,
    init_dist_context,
    partition_experts,
    partition_layers,
)
from quantools.io.decoder import DecoderRegistry
from quantools.io.loader import LazyShardLoader, StorageTransport
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit
from quantools.telemetry import StageProfiler
from quantools.topology.adapter import parse_topology


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_init_dist_context_single_process_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    ctx = init_dist_context(backend="gloo")
    assert ctx.rank == 0
    assert ctx.world_size == 1
    assert ctx.local_rank == 0
    assert ctx.backend == "gloo"
    assert ctx.is_distributed is False
    assert ctx.device.type == "cpu"

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    ctx_single_env = init_dist_context(backend="gloo")
    assert ctx_single_env.world_size == 1
    assert ctx_single_env.is_distributed is False


def test_activation_cache_modes_roundtrip(tmp_path: Path) -> None:
    batch = ActivationBatch(
        hidden_states=torch.randn(2, 6, 128, dtype=torch.float32),
        attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool),
        position_ids=torch.arange(6, dtype=torch.int64).unsqueeze(0).expand(2, -1).clone(),
        router_indices={0: torch.tensor([0, 2], dtype=torch.int64), 3: torch.tensor([1], dtype=torch.int64)},
    )

    for mode, cache_dir in [
        ("gpu_stream", None),
        ("shm", tmp_path / "shm_cache"),
        ("disk", tmp_path / "disk_cache"),
    ]:
        cache = ActivationCache(mode=mode, cache_dir=cache_dir, dtype=torch.bfloat16)  # type: ignore[arg-type]
        cache.put("model.layers.0", batch)
        assert "model.layers.0" in cache

        restored = cache.get("model.layers.0", torch.device("cpu"))
        assert restored.hidden_states.shape == (2, 6, 128)
        assert restored.hidden_states.dtype == torch.bfloat16
        assert torch.allclose(restored.hidden_states, batch.hidden_states.to(torch.bfloat16))
        assert restored.attention_mask is not None
        assert restored.attention_mask.dtype == torch.bool
        assert torch.equal(restored.attention_mask, batch.attention_mask)  # type: ignore[arg-type]
        assert restored.position_ids is not None
        assert torch.equal(restored.position_ids, batch.position_ids)  # type: ignore[arg-type]
        assert restored.router_indices is not None
        assert set(restored.router_indices.keys()) == {0, 3}
        assert torch.equal(restored.router_indices[0], batch.router_indices[0])  # type: ignore[index]
        assert torch.equal(restored.router_indices[3], batch.router_indices[3])  # type: ignore[index]

        cache.evict("model.layers.0")
        assert "model.layers.0" not in cache
        with pytest.raises(KeyError):
            cache.get("model.layers.0", torch.device("cpu"))

    with pytest.raises(ValueError, match="Unsupported"):
        ActivationCache(mode="invalid_mode", cache_dir=None)  # type: ignore[arg-type]


def test_partition_experts_balanced_and_modulo() -> None:
    # Balanced bin-packing on skewed token counts
    counts = [100, 10, 90, 5]
    r0 = partition_experts(4, world_size=2, rank=0, token_counts=counts)
    r1 = partition_experts(4, world_size=2, rank=1, token_counts=counts)
    assert r0 == [0, 3]
    assert r1 == [2, 1]
    assert sorted(r0 + r1) == [0, 1, 2, 3]

    # Modulo fallback when token_counts is None
    assert partition_experts(4, world_size=2, rank=0, token_counts=None) == [0, 2]
    assert partition_experts(4, world_size=2, rank=1, token_counts=None) == [1, 3]

    # Contiguous balanced layer partitioning
    layers = [f"model.layers.{i}" for i in range(5)]
    assert partition_layers(layers, world_size=2, rank=0) == ["model.layers.0", "model.layers.1", "model.layers.2"]
    assert partition_layers(layers, world_size=2, rank=1) == ["model.layers.3", "model.layers.4"]

    with pytest.raises(ValueError):
        partition_experts(4, world_size=2, rank=2)
    with pytest.raises(ValueError):
        partition_experts(4, world_size=2, rank=0, token_counts=[1, 2])


def test_layer_streaming_error_propagation_vs_cached_fp(tiny_moe_bf16_dir: Path, tmp_path: Path) -> None:
    topo = parse_topology(tiny_moe_bf16_dir)
    loader = LazyShardLoader(tiny_moe_bf16_dir, topo, DecoderRegistry())
    dist_ctx = DistContext()
    transport = StorageTransport(mode="shared_posix", dist_ctx=dist_ctx)
    cache = ActivationCache(mode="disk", cache_dir=tmp_path / "act_cache", dtype=torch.bfloat16)
    profiler = StageProfiler()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=transport,
        cache=cache,
        profiler=profiler,
        dist_ctx=dist_ctx,
        forward_mode="layer_stream",
    )

    calib_tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    def _run_unit(unit: LayerUnit, weights: dict[str, torch.Tensor], batch: ActivationBatch, perturb_layer0: bool):
        x = batch.hidden_states
        if unit.kind == "embed":
            w = weights["model.embed_tokens.weight"]
            out = w[x]
            return ActivationBatch(hidden_states=out), out.detach().clone()
        if unit.kind == "decoder":
            assert f"{unit.name}.self_attn.q_proj.weight" in weights
            w_q = weights[f"{unit.name}.self_attn.q_proj.weight"]
            out = x @ w_q.t()
            if perturb_layer0 and unit.name == "model.layers.0":
                out = out + 50.0
            return ActivationBatch(hidden_states=out), x.detach().clone()
        if unit.kind == "final_norm":
            w_n = weights["model.norm.weight"]
            out = x * w_n
            return ActivationBatch(hidden_states=out), x.detach().clone()
        w_lm = weights["lm_head.weight"]
        out = x @ w_lm.t()
        return ActivationBatch(hidden_states=out), x.detach().clone()

    # 1. Clean FP pass populates cache with reference inputs
    fp_inputs = engine.run_streaming_pass(
        loader,
        calib_tokens,
        lambda u, w, b: _run_unit(u, w, b, perturb_layer0=False),
        error_propagation=True,
        prefetch=True,
    )

    # 2. Perturbed pass with error_propagation=True -> layer 1 sees perturbed output of layer 0
    prop_inputs = engine.run_streaming_pass(
        loader,
        calib_tokens,
        lambda u, w, b: _run_unit(u, w, b, perturb_layer0=True),
        error_propagation=True,
        prefetch=False,
    )
    assert not torch.allclose(prop_inputs["model.layers.1"], fp_inputs["model.layers.1"], atol=1.0)

    # 3. Perturbed pass with error_propagation=False -> layer 1 reads cached FP activation
    cached_inputs = engine.run_streaming_pass(
        loader,
        calib_tokens,
        lambda u, w, b: _run_unit(u, w, b, perturb_layer0=True),
        error_propagation=False,
        prefetch=True,
    )
    assert torch.allclose(cached_inputs["model.layers.1"], fp_inputs["model.layers.1"])

    # 4. selected_units skips untouched layers cleanly and weights are freed immediately after unit_fn
    invoked: list[str] = []
    seen_weight_dicts: list[dict[str, torch.Tensor]] = []

    def _selected_fn(u: LayerUnit, w: dict[str, torch.Tensor], b: ActivationBatch):
        invoked.append(u.name)
        seen_weight_dicts.append(w)
        return _run_unit(u, w, b, perturb_layer0=False)

    partial = engine.run_streaming_pass(
        loader,
        calib_tokens,
        _selected_fn,
        error_propagation=False,
        selected_units={"model.layers.1", "model.layers.3"},
        prefetch=True,
    )
    assert invoked == ["model.layers.1", "model.layers.3"]
    assert set(partial.keys()) == {"model.layers.1", "model.layers.3"}
    assert all(len(d) == 0 for d in seen_weight_dicts)

    # 5. StageProfiler recorded non-zero io_decode and compute timings for every unit and exports JSON
    summary = profiler.summary()
    for unit in topo.units:
        assert summary[unit.name]["io_decode"] > 0.0
        assert summary[unit.name]["compute"] > 0.0
    prof_path = tmp_path / "stage_profile.json"
    profiler.save_json(prof_path)
    loaded_prof = json.loads(prof_path.read_text(encoding="utf-8"))
    assert loaded_prof == summary

    # 6. run_layer_parallel loads cached activations lazily one unit at a time (never all upfront)
    events: list[str] = []
    orig_get = cache.get

    def _spied_get(unit_name: str, device: torch.device) -> ActivationBatch:
        events.append(f"get:{unit_name}")
        return orig_get(unit_name, device)

    cache.get = _spied_get  # type: ignore[method-assign]
    lp_res = engine.run_layer_parallel(
        loader,
        ["model.layers.0", "model.layers.1", "model.layers.2", "model.layers.3"],
        lambda u, w, b: (
            events.append(f"work:{u.name}"),
            float(b.hidden_states.abs().mean().item()),
        )[1],
    )
    assert events == [
        "get:model.layers.0",
        "work:model.layers.0",
        "get:model.layers.1",
        "work:model.layers.1",
        "get:model.layers.2",
        "work:model.layers.2",
        "get:model.layers.3",
        "work:model.layers.3",
    ]
    assert set(lp_res.keys()) == {
        "model.layers.0",
        "model.layers.1",
        "model.layers.2",
        "model.layers.3",
    }


def _distributed_engine_worker(
    rank: int,
    world_size: int,
    port: int,
    model_dir_str: str,
    cache_dir_str: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        dist_ctx = init_dist_context(backend="gloo")
        assert dist_ctx.rank == rank
        assert dist_ctx.world_size == world_size
        assert dist_ctx.is_distributed is True

        model_dir = Path(model_dir_str)
        topo = parse_topology(model_dir)
        loader = LazyShardLoader(model_dir, topo, DecoderRegistry()) if rank == 0 else None
        transport = StorageTransport(mode="rank0_scatter_gather", dist_ctx=dist_ctx)
        cache = ActivationCache(mode="shm", cache_dir=Path(cache_dir_str), dtype=torch.bfloat16)
        profiler = StageProfiler()
        engine = LayerStreamingEngine(
            topology=topo,
            transport=transport,
            cache=cache,
            profiler=profiler,
            dist_ctx=dist_ctx,
            forward_mode="layer_stream",
        )

        # Verify MoE EP partitioning in layer_stream mode
        calib_tokens = torch.tensor([[2, 5, 7]], dtype=torch.long)
        seen_experts_by_layer: dict[str, list[int]] = {}

        def _ep_stream_fn(unit: LayerUnit, weights: dict[str, torch.Tensor], batch: ActivationBatch):
            if unit.kind == "embed":
                out = weights["model.embed_tokens.weight"][batch.hidden_states]
                return ActivationBatch(hidden_states=out), unit.name
            if unit.kind == "decoder":
                present = [
                    eid
                    for eid in sorted(unit.moe_experts.keys())
                    if f"{unit.name}.mlp.experts.{eid}.gate_proj.weight" in weights
                ]
                seen_experts_by_layer[unit.name] = present
                out = batch.hidden_states @ weights[f"{unit.name}.self_attn.q_proj.weight"].t()
                return ActivationBatch(hidden_states=out), unit.name
            return batch, unit.name

        stream_res = engine.run_streaming_pass(loader, calib_tokens, _ep_stream_fn, error_propagation=True)
        assert len(stream_res) == len(topo.units)
        expected_eids = [0, 2] if rank == 0 else [1, 3]
        for layer_idx in range(4):
            assert seen_experts_by_layer[f"model.layers.{layer_idx}"] == expected_eids

        # Verify run_layer_parallel across 4 decoder layers -> 2 disjoint layers per rank, gathered across all ranks
        decoder_names = [f"model.layers.{i}" for i in range(4)]
        local_worked: list[str] = []

        def _parallel_worker(unit: LayerUnit, weights: dict[str, torch.Tensor], cached_batch: ActivationBatch):
            local_worked.append(unit.name)
            # In layer-parallel mode, rank owns all experts for its assigned layer
            assert len([k for k in weights if ".mlp.experts." in k and k.endswith(".gate_proj.weight")]) == 4
            val = float(cached_batch.hidden_states.abs().mean().item())
            return {"rank": rank, "unit": unit.name, "act_mean": val}

        gathered = engine.run_layer_parallel(loader, decoder_names, _parallel_worker)
        expected_local = ["model.layers.0", "model.layers.1"] if rank == 0 else ["model.layers.2", "model.layers.3"]
        assert local_worked == expected_local
        assert set(gathered.keys()) == set(decoder_names)
        assert gathered["model.layers.0"]["rank"] == 0
        assert gathered["model.layers.1"]["rank"] == 0
        assert gathered["model.layers.2"]["rank"] == 1
        assert gathered["model.layers.3"]["rank"] == 1

        # Verify optional forward_mode="pp" across 2 ranks
        pp_engine = LayerStreamingEngine(
            topology=topo,
            transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
            cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
            profiler=StageProfiler(),
            dist_ctx=dist_ctx,
            forward_mode="pp",
        )
        pp_loader = LazyShardLoader(model_dir, topo, DecoderRegistry())
        pp_local_units: list[str] = []

        def _pp_fn(unit: LayerUnit, weights: dict[str, torch.Tensor], batch: ActivationBatch):
            pp_local_units.append(unit.name)
            if unit.kind == "embed":
                return ActivationBatch(hidden_states=weights["model.embed_tokens.weight"][batch.hidden_states]), rank
            if unit.kind == "decoder":
                return ActivationBatch(hidden_states=batch.hidden_states @ weights[f"{unit.name}.self_attn.q_proj.weight"].t()), rank
            return batch, rank

        pp_res = pp_engine.run_streaming_pass(pp_loader, calib_tokens, _pp_fn, error_propagation=True)
        expected_stage = partition_layers([u.name for u in topo.units], world_size, rank)
        assert pp_local_units == expected_stage
        assert set(pp_res.keys()) == {u.name for u in topo.units}
        for uname in expected_stage:
            assert pp_res[uname] == rank

        # Verify run_layer_parallel syncs missing cached batches into self.cache (not all held in VRAM)
        # when only rank 0 holds gpu_stream cache
        r0_cache = ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16)
        if rank == 0:
            for lname in decoder_names:
                r0_cache.put(lname, ActivationBatch(hidden_states=torch.ones(1, 3, 128, dtype=torch.bfloat16)))
        sync_engine = LayerStreamingEngine(
            topology=topo,
            transport=StorageTransport(mode="shared_posix", dist_ctx=dist_ctx),
            cache=r0_cache,
            profiler=StageProfiler(),
            dist_ctx=dist_ctx,
            forward_mode="layer_stream",
        )
        synced_res = sync_engine.run_layer_parallel(
            pp_loader,
            decoder_names,
            lambda u, w, b: float(b.hidden_states.sum().item()),
        )
        assert synced_res == {lname: 1.0 * 3 * 128 for lname in decoder_names}
        for lname in expected_local:
            assert lname in r0_cache

        # Verify forward_mode="pp" under rank0_scatter_gather (rank 1 gets loader=None)
        sg_pp_cache = ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16)
        sg_pp_engine = LayerStreamingEngine(
            topology=topo,
            transport=StorageTransport(mode="rank0_scatter_gather", dist_ctx=dist_ctx),
            cache=sg_pp_cache,
            profiler=StageProfiler(),
            dist_ctx=dist_ctx,
            forward_mode="pp",
        )
        sg_pp_local_units: list[str] = []

        def _sg_pp_fn(unit: LayerUnit, weights: dict[str, torch.Tensor], batch: ActivationBatch):
            sg_pp_local_units.append(unit.name)
            if unit.kind == "embed":
                out = weights["model.embed_tokens.weight"][batch.hidden_states]
                return ActivationBatch(hidden_states=out), float(out.float().sum().item())
            if unit.kind == "decoder":
                assert len([k for k in weights if ".mlp.experts." in k and k.endswith(".gate_proj.weight")]) == 4
                out = batch.hidden_states @ weights[f"{unit.name}.self_attn.q_proj.weight"].t()
                return ActivationBatch(hidden_states=out), float(out.float().sum().item())
            if unit.kind == "final_norm":
                out = batch.hidden_states * weights["model.norm.weight"]
                return ActivationBatch(hidden_states=out), float(out.float().sum().item())
            out = batch.hidden_states @ weights["lm_head.weight"].t()
            return ActivationBatch(hidden_states=out), float(out.float().sum().item())

        sg_pp_res = sg_pp_engine.run_streaming_pass(
            loader if rank == 0 else None,
            calib_tokens,
            _sg_pp_fn,
            error_propagation=True,
        )
        assert sg_pp_local_units == expected_stage
        assert set(sg_pp_res.keys()) == {u.name for u in topo.units}

        # Verify rank0_scatter_gather PP activation chain matches single-rank sequential output
        if rank == 0:
            ref_engine = LayerStreamingEngine(
                topology=topo,
                transport=StorageTransport(mode="shared_posix", dist_ctx=DistContext()),
                cache=ActivationCache(mode="gpu_stream", cache_dir=None, dtype=torch.bfloat16),
                profiler=StageProfiler(),
                dist_ctx=DistContext(),
                forward_mode="layer_stream",
            )
            ref_res = ref_engine.run_streaming_pass(
                loader,
                calib_tokens,
                _sg_pp_fn,
                error_propagation=True,
                prefetch=False,
            )
            for uname in ref_res:
                assert sg_pp_res[uname] == pytest.approx(ref_res[uname], rel=1e-5, abs=1e-5)
    finally:
        dist.destroy_process_group()


def test_layer_parallel_and_moe_ep_across_2_ranks(tiny_moe_bf16_dir: Path, tmp_path: Path) -> None:
    port = _find_free_port()
    cache_dir = tmp_path / "dist_shm_cache"
    mp.spawn(
        _distributed_engine_worker,
        args=(2, port, str(tiny_moe_bf16_dir), str(cache_dir)),
        nprocs=2,
        join=True,
    )
