from __future__ import annotations

import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import safe_open

from quantools.io.decoder import DecoderRegistry, SourceWeightDecoder
from quantools.io.loader import LazyShardLoader, StorageTransport
from quantools.schema.types import DistContext, LayerUnit, TensorRef
from quantools.topology.adapter import parse_topology


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _quantize_block_fp8_ref(
    w: torch.Tensor, block_size: tuple[int, int] = (128, 128)
) -> tuple[torch.Tensor, torch.Tensor]:
    import math

    m, n = w.shape
    bm, bn = block_size
    gm, gn = math.ceil(m / bm), math.ceil(n / bn)
    w_f32 = w.to(torch.float32)
    q_out = torch.empty((m, n), dtype=torch.float8_e4m3fn)
    scale_inv = torch.empty((gm, gn), dtype=torch.float32)
    fp8_max = 448.0
    for i in range(gm):
        r0, r1 = i * bm, min((i + 1) * bm, m)
        for j in range(gn):
            c0, c1 = j * bn, min((j + 1) * bn, n)
            blk = w_f32[r0:r1, c0:c1]
            amax = blk.abs().max().clamp(min=1e-12)
            s = (amax / fp8_max).item()
            scale_inv[i, j] = s
            q_out[r0:r1, c0:c1] = (blk / s).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q_out, scale_inv


def test_block_fp8_decode_handles_non_divisible_tail_shapes() -> None:
    gen = torch.Generator().manual_seed(101)
    ref_bf16 = (torch.randn((130, 260), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q_fp8, scale_inv = _quantize_block_fp8_ref(ref_bf16, block_size=(128, 128))
    assert scale_inv.shape == (2, 3)

    registry = DecoderRegistry()
    raw = {"w.weight": q_fp8, "w.weight_scale_inv": scale_inv}
    ref = TensorRef(
        key="w.weight",
        shard_file="model.safetensors",
        scale_key="w.weight_scale_inv",
        source_format="block_fp8",
    )

    decoded = registry.decode_tensor_ref(
        raw, ref, target_dtype=torch.bfloat16, meta={"block_size": [128, 128]}
    )
    assert decoded.shape == (130, 260)
    assert decoded.dtype == torch.bfloat16
    max_err = (decoded.float() - ref_bf16.float()).abs().max().item()
    assert max_err < 1e-2

    # Also works with default [128, 128] block_size when meta is omitted
    decoded_default = registry.decode_tensor_ref(raw, ref, target_dtype=torch.bfloat16)
    assert torch.equal(decoded, decoded_default)


def test_native_fp4_kimi_decoder_accuracy_and_custom_registration(tiny_moe_fp4_dir: Path) -> None:
    topo = parse_topology(tiny_moe_fp4_dir)
    registry = DecoderRegistry()
    loader = LazyShardLoader(tiny_moe_fp4_dir, topo, registry)
    unit = topo.units[1]  # model.layers.0

    raw = loader.load_unit_tensors(unit, expert_ids=[0], decode=False)
    q_ref = unit.tensor_refs["model.layers.0.self_attn.q_proj.weight"]
    assert raw[q_ref.key].dtype == torch.uint8
    assert raw[q_ref.key].shape == (128, 64)
    assert q_ref.scale_key is not None and raw[q_ref.scale_key].shape == (128, 4)

    decoded = registry.decode_tensor_ref(raw, q_ref, target_dtype=torch.bfloat16, meta={"group_size": 32})
    assert decoded.shape == (128, 128)
    assert decoded.dtype == torch.bfloat16
    assert torch.isfinite(decoded).all()

    # Check int32 8-nibble packing + global_scale + non-divisible column count (260 % 32 != 0)
    # 260 elements -> 130 uint8 bytes -> ceil(260/8)=33 int32s (or 256 elements -> 32 int32s);
    # test exact int32 packing with 8 nibbles/int32 and non-divisible N=264 (33 int32s, 264 % 32 == 8 != 0)
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(77)
    codes = torch.randint(0, 16, (130, 264), generator=gen, dtype=torch.int32)
    packed_int32 = torch.zeros((130, 33), dtype=torch.int32)
    for nibble in range(8):
        packed_int32 = packed_int32 | ((codes[:, nibble::8] & 0x0F) << (4 * nibble))

    block_scale = torch.full((130, 9), 0.25, dtype=torch.bfloat16)  # ceil(264/32) = 9
    global_scale = torch.tensor(2.0, dtype=torch.float32)
    expected = (
        e2m1_lut[codes]
        * block_scale.float().repeat_interleave(32, dim=1)[:, :264]
        * global_scale
    ).to(torch.bfloat16)

    raw_int32 = {
        "proj.weight": packed_int32,
        "proj.weight_scale": block_scale,
        "proj.weight_global_scale": global_scale,
    }
    int32_ref = TensorRef(
        key="proj.weight",
        shard_file="m.safetensors",
        scale_key="proj.weight_scale",
        global_scale_key="proj.weight_global_scale",
        source_format="nvfp4",
    )
    decoded_int32 = registry.decode_tensor_ref(
        raw_int32, int32_ref, target_dtype=torch.bfloat16, meta={"group_size": 32}
    )
    assert decoded_int32.shape == (130, 264)
    assert torch.allclose(decoded_int32.float(), expected.float(), atol=1e-3, rtol=1e-3)

    # Custom decoder registration
    class OffsetDecoder:
        def decode(
            self,
            weight: torch.Tensor,
            scale: torch.Tensor | None,
            global_scale: torch.Tensor | None,
            meta: dict,
        ) -> torch.Tensor:
            return (weight.to(torch.float32) + 1.0).to(meta.get("target_dtype", torch.bfloat16))

    registry.register("custom_fp4", OffsetDecoder())
    custom_ref = TensorRef(key="w", shard_file="m.safetensors", source_format="custom_fp4")
    custom_out = registry.decode_tensor_ref({"w": torch.zeros((4, 4), dtype=torch.int8)}, custom_ref)
    assert torch.equal(custom_out, torch.ones((4, 4), dtype=torch.bfloat16))


def test_lazy_loader_preserve_source_vs_decode_bf16(tiny_moe_fp8_dir: Path) -> None:
    topo = parse_topology(tiny_moe_fp8_dir)
    loader = LazyShardLoader(tiny_moe_fp8_dir, topo, DecoderRegistry())
    unit = topo.units[1]  # model.layers.0

    # decode=False preserves weight + weight_scale_inv untouched
    preserved = loader.load_unit_tensors(unit, expert_ids=[0, 2], decode=False)
    assert "model.layers.0.self_attn.q_proj.weight" in preserved
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in preserved
    assert preserved["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert preserved["model.layers.0.self_attn.q_proj.weight_scale_inv"].dtype == torch.float32
    assert preserved["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in preserved
    assert "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv" in preserved
    assert "model.layers.0.mlp.experts.2.gate_proj.weight" in preserved
    assert "model.layers.0.mlp.experts.1.gate_proj.weight" not in preserved
    assert "model.layers.0.mlp.experts.3.gate_proj.weight" not in preserved

    # decode=True returns BF16 weights without scale_inv keys
    decoded = loader.load_unit_tensors(unit, expert_ids=[0, 2], decode=True)
    assert not any(k.endswith("_scale_inv") for k in decoded)
    assert decoded["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
    assert decoded["model.layers.0.mlp.experts.0.gate_proj.weight"].dtype == torch.bfloat16
    assert "model.layers.0.mlp.experts.1.gate_proj.weight" not in decoded


def _scatter_gather_worker(rank: int, world_size: int, port: int, model_dir_str: str, out_dir_str: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model_dir = Path(model_dir_str)
        out_dir = Path(out_dir_str)
        topo = parse_topology(model_dir) if rank == 0 else None

        # Broadcast minimal unit metadata in real usage; here unit structure is derived from config/topology
        unit_box = [topo.units[1] if topo is not None else None]
        dist.broadcast_object_list(unit_box, src=0)
        unit: LayerUnit = unit_box[0]  # type: ignore[assignment]

        loader = LazyShardLoader(model_dir, topo, DecoderRegistry()) if rank == 0 else None
        dist_ctx = DistContext(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            device=torch.device("cpu"),
            backend="gloo",
            is_distributed=True,
        )
        transport = StorageTransport(mode="rank0_scatter_gather", dist_ctx=dist_ctx)
        assigned = [0, 1] if rank == 0 else [2, 3]

        local_tensors = transport.fetch_unit_weights(loader, unit, assigned_experts=assigned, decode=True)

        # Rank 1 must have dense tensors + ONLY experts 2 and 3
        assert "model.layers.0.self_attn.q_proj.weight" in local_tensors
        if rank == 1:
            assert "model.layers.0.mlp.experts.2.gate_proj.weight" in local_tensors
            assert "model.layers.0.mlp.experts.3.gate_proj.weight" in local_tensors
            assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in local_tensors
            assert "model.layers.0.mlp.experts.1.gate_proj.weight" not in local_tensors
        else:
            assert "model.layers.0.mlp.experts.0.gate_proj.weight" in local_tensors
            assert "model.layers.0.mlp.experts.1.gate_proj.weight" in local_tensors
            assert "model.layers.0.mlp.experts.2.gate_proj.weight" not in local_tensors

        saved_path = transport.gather_unit_shards(local_tensors, out_dir, unit.name)
        if rank == 0:
            assert saved_path is not None and saved_path.exists()
            with safe_open(saved_path, framework="pt", device="cpu") as f:
                saved_keys = set(f.keys())
                expected_keys = set(unit.tensor_refs.keys())
                for eid in range(4):
                    expected_keys.update(unit.moe_experts[eid].keys())
                assert saved_keys == expected_keys

                full_ref = loader.load_unit_tensors(unit, expert_ids=None, decode=True)  # type: ignore[union-attr]
                for k in expected_keys:
                    assert torch.equal(f.get_tensor(k), full_ref[k])
        else:
            assert saved_path is None
    finally:
        dist.destroy_process_group()


def test_storage_transport_rank0_scatter_gather_without_shared_fs(
    tiny_moe_bf16_dir: Path, tmp_path: Path
) -> None:
    port = _find_free_port()
    out_dir = tmp_path / "gathered_out"
    mp.spawn(
        _scatter_gather_worker,
        args=(2, port, str(tiny_moe_bf16_dir), str(out_dir)),
        nprocs=2,
        join=True,
    )
    assert (out_dir / "model.layers.0.safetensors").exists()


def _scatter_gather_fp8_preserve_worker(
    rank: int, world_size: int, port: int, model_dir_str: str, out_dir_str: str
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model_dir = Path(model_dir_str)
        out_dir = Path(out_dir_str)
        topo = parse_topology(model_dir) if rank == 0 else None
        unit_box = [topo.units[1] if topo is not None else None]
        dist.broadcast_object_list(unit_box, src=0)
        unit: LayerUnit = unit_box[0]  # type: ignore[assignment]

        loader = LazyShardLoader(model_dir, topo, DecoderRegistry()) if rank == 0 else None
        dist_ctx = DistContext(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            device=torch.device("cpu"),
            backend="gloo",
            is_distributed=True,
        )
        transport = StorageTransport(mode="rank0_scatter_gather", dist_ctx=dist_ctx)
        assigned = [0, 1] if rank == 0 else [2, 3]
        local_tensors = transport.fetch_unit_weights(loader, unit, assigned_experts=assigned, decode=False)

        assert local_tensors["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
        assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in local_tensors
        if rank == 1:
            assert "model.layers.0.mlp.experts.2.gate_proj.weight_scale_inv" in local_tensors
            assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in local_tensors

        saved_path = transport.gather_unit_shards(local_tensors, out_dir, unit.name)
        if rank == 0:
            assert saved_path is not None and saved_path.exists()
            with safe_open(saved_path, framework="pt", device="cpu") as f:
                assert "model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv" in set(f.keys())
                assert f.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype == torch.float8_e4m3fn
        else:
            assert saved_path is None
    finally:
        dist.destroy_process_group()


def test_storage_transport_shared_posix_and_fp8_scatter_gather(
    tiny_moe_fp8_dir: Path, tmp_path: Path
) -> None:
    topo = parse_topology(tiny_moe_fp8_dir)
    loader = LazyShardLoader(tiny_moe_fp8_dir, topo, DecoderRegistry())
    unit = topo.units[1]

    # shared_posix single-rank direct read & write
    posix_transport = StorageTransport(mode="shared_posix", dist_ctx=DistContext())
    loaded = posix_transport.fetch_unit_weights(loader, unit, assigned_experts=[1], decode=True)
    assert "model.layers.0.mlp.experts.1.gate_proj.weight" in loaded
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in loaded
    posix_out = posix_transport.gather_unit_shards(loaded, tmp_path / "posix_out", unit.name)
    assert posix_out == tmp_path / "posix_out" / "model.layers.0.safetensors"
    assert posix_out.exists()

    # rank0_scatter_gather with float8_e4m3fn + scale_inv preserved (decode=False)
    port = _find_free_port()
    out_dir = tmp_path / "fp8_gathered"
    mp.spawn(
        _scatter_gather_fp8_preserve_worker,
        args=(2, port, str(tiny_moe_fp8_dir), str(out_dir)),
        nprocs=2,
        join=True,
    )
    assert (out_dir / "model.layers.0.safetensors").exists()


def test_compressed_tensors_weight_packed_fp4_loader_decodes_with_weight_shape(tmp_path: Path) -> None:
    import json
    from safetensors.torch import save_file

    # Create a compressed-tensors .weight_packed FP4 checkpoint with non-multiple-of-8 trailing cols (in_features=60)
    model_dir = tmp_path / "ct_fp4_src"
    model_dir.mkdir()
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    gen = torch.Generator().manual_seed(303)
    in_f, out_f, gs = 60, 32, 30
    codes = torch.randint(0, 16, (out_f, in_f), generator=gen, dtype=torch.int32)
    packed_cols = 8  # ceil(60 / 8) = 8 -> 64 nibbles, trailing 4 padded
    packed_i32 = torch.zeros((out_f, packed_cols), dtype=torch.int32)
    for nibble in range(8):
        sl = codes[:, nibble::8]
        packed_i32[:, : sl.shape[1]] |= (sl & 0x0F) << (4 * nibble)
    w_shape = torch.tensor([out_f, in_f], dtype=torch.int64)
    w_scale = torch.full((out_f, in_f // gs), 0.25, dtype=torch.bfloat16)
    expected = (e2m1_lut[codes] * w_scale.float().repeat_interleave(gs, dim=1)).to(torch.bfloat16)

    tensors = {
        "model.embed_tokens.weight": torch.randn((16, in_f), generator=gen, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight_packed": packed_i32,
        "model.layers.0.self_attn.q_proj.weight_shape": w_shape,
        "model.layers.0.self_attn.q_proj.weight_scale": w_scale,
        "model.norm.weight": torch.ones(in_f, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((16, in_f), generator=gen, dtype=torch.bfloat16),
    }
    save_file(tensors, model_dir / "model.safetensors")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 1,
                "hidden_size": in_f,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 16,
                "tie_word_embeddings": False,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g0": {
                            "format": "pack-quantized",
                            "targets": ["Linear"],
                            "weights": {"num_bits": 4, "type": "float", "float_dtype": "fp4_e2m1", "group_size": gs},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    topo = parse_topology(model_dir)
    q_ref = topo.units[1].tensor_refs["model.layers.0.self_attn.q_proj.weight_packed"]
    assert q_ref.shape_key == "model.layers.0.self_attn.q_proj.weight_shape"
    assert q_ref.scale_key == "model.layers.0.self_attn.q_proj.weight_scale"
    assert q_ref.source_format in ("fp4", "nvfp4", "mxfp4")

    loader = LazyShardLoader(model_dir, topo, DecoderRegistry())
    raw = loader.load_unit_tensors(topo.units[1], decode=False)
    assert "model.layers.0.self_attn.q_proj.weight_shape" in raw
    assert "model.layers.0.self_attn.q_proj.weight_packed" in raw

    decoded = loader.load_unit_tensors(topo.units[1], decode=True)
    assert "model.layers.0.self_attn.q_proj.weight" in decoded
    assert "model.layers.0.self_attn.q_proj.weight_packed" not in decoded
    w_dec = decoded["model.layers.0.self_attn.q_proj.weight"]
    assert w_dec.shape == (out_f, in_f)
    assert torch.allclose(w_dec.float(), expected.float(), atol=1e-3, rtol=1e-3)
