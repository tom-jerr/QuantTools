from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantools.backends.native_rtn import NativeRTNBackend
from quantools.export import (
    CheckpointValidator,
    ShardExporter,
    ValidationReport,
    check_hotswap_compatibility,
    format_unit_tensors,
    pack_int4_to_int32,
    unpack_int32_to_int4,
    validate_checkpoint,
)
from quantools.io.decoder import DecoderRegistry
from quantools.io.loader import LazyShardLoader
from quantools.qat import FakeQuantModule, QATExecutor
from quantools.schema.recipe import (
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    ResolvedModuleConfig,
    TransformConfig,
    resolve_unit_config,
)
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult, TensorRef
from quantools.topology.adapter import ModelTopology, parse_topology


def _make_mixed_unit_and_weights(
    unit_name: str = "model.layers.0",
    h: int = 64,
    kv_dim: int = 32,
    seed: int = 11,
) -> tuple[LayerUnit, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    weights = {
        f"{unit_name}.input_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        f"{unit_name}.self_attn.q_proj.weight": randn(h, h),
        f"{unit_name}.self_attn.k_proj.weight": randn(kv_dim, h),
        f"{unit_name}.self_attn.v_proj.weight": randn(kv_dim, h),
        f"{unit_name}.self_attn.o_proj.weight": randn(h, h),
        f"{unit_name}.post_attention_layernorm.weight": torch.ones(h, dtype=torch.bfloat16),
        f"{unit_name}.mlp.gate.weight": randn(4, h),
        f"{unit_name}.mlp.down_proj.weight": randn(h, h),
    }
    refs = {k: TensorRef(key=k, shard_file="src.safetensors") for k in weights}
    unit = LayerUnit(index=0, name=unit_name, kind="decoder", tensor_refs=refs)
    return unit, weights


def test_int4_pack_unpack_roundtrip_and_mixed_config_groups(tmp_path: Path) -> None:
    # 1. Direct INT4 pack/unpack roundtrip: upstream +8 offset-binary bit layout (-8->0x0, 0->0x8, 7->0xF)
    layout_vec = torch.tensor([[-8, 0, 7, -1, 1, -7, 3, -4]], dtype=torch.int8)
    layout_packed, layout_shape = pack_int4_to_int32(layout_vec, signed=True)
    word = int(layout_packed.item())
    assert (word >> 0) & 0xF == 0x0
    assert (word >> 4) & 0xF == 0x8
    assert (word >> 8) & 0xF == 0xF
    assert torch.equal(unpack_int32_to_int4(layout_packed, layout_shape, signed=True), layout_vec)

    q_signed = torch.randint(-8, 8, (17, 37), dtype=torch.int8)
    packed_s, shape_s = pack_int4_to_int32(q_signed)
    assert packed_s.dtype == torch.int32
    assert packed_s.shape == (17, math.ceil(37 / 8))
    assert shape_s.dtype == torch.int64
    assert shape_s.tolist() == [17, 37]
    unpacked_s = unpack_int32_to_int4(packed_s, shape_s)
    assert unpacked_s.dtype == torch.int8
    assert torch.equal(unpacked_s, q_signed)

    # Unsigned asymmetric [0, 15] including values confined to [0, 7] must stay unshifted when signed=False
    q_unsigned = torch.randint(0, 16, (9, 26), dtype=torch.uint8)
    packed_u, shape_u = pack_int4_to_int32(q_unsigned)
    assert packed_u.dtype == torch.int32
    assert packed_u.shape == (9, math.ceil(26 / 8))
    unpacked_u = unpack_int32_to_int4(packed_u, shape_u, signed=False)
    assert torch.equal(unpacked_u.to(torch.uint8), q_unsigned)

    q_asym_small = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int8)
    res_asym_small = QuantizedUnitResult(
        unit_name="model.layers.0",
        tensors={
            "model.layers.0.proj.weight": q_asym_small,
            "model.layers.0.proj.weight_scale": torch.ones((1, 1), dtype=torch.float32),
            "model.layers.0.proj.weight_zero_point": torch.zeros((1, 1), dtype=torch.int32),
        },
        config_groups=[
            {
                "group_name": "g_asym",
                "targets": ["model.layers.0.proj"],
                "weights": {"num_bits": 4, "type": "int", "symmetric": False, "strategy": "group", "group_size": 8},
            }
        ],
    )
    packed_asym_tensors, _ = format_unit_tensors(res_asym_small)
    asym_word = int(packed_asym_tensors["model.layers.0.proj.weight_packed"].item())
    assert (asym_word >> 0) & 0xF == 0x0
    assert (asym_word >> 4) & 0xF == 0x1
    assert (asym_word >> 28) & 0xF == 0x7
    assert torch.equal(
        unpack_int32_to_int4(
            packed_asym_tensors["model.layers.0.proj.weight_packed"],
            packed_asym_tensors["model.layers.0.proj.weight_shape"],
            signed=False,
        ).to(torch.int8),
        q_asym_small,
    )

    # 2. Mixed precision checkpoint: INT4 group-wise + INT8 channel-wise + FP8 + BF16 ignore + KV per-head + online Hadamard
    unit, weights = _make_mixed_unit_and_weights("model.layers.0", h=64, kv_dim=32)
    calib = ActivationBatch(hidden_states=torch.randn(2, 6, 64, dtype=torch.bfloat16) * 0.1)

    recipe = Recipe(
        model_path=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        kv_cache=KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="head"),
        defaults=QuantScheme(w_bits=4, w_type="int", w_symmetric=True, w_strategy="group", group_size=32),
        overrides=[
            OverrideRule(
                pattern="*.k_proj*",
                scheme=QuantScheme(w_bits=8, w_type="int", w_symmetric=True, w_strategy="channel"),
            ),
            OverrideRule(
                pattern="*.v_proj*",
                scheme=QuantScheme(w_bits=8, w_type="float", w_float_dtype="fp8_e4m3", w_strategy="channel"),
            ),
            OverrideRule(
                pattern="*.mlp.gate*",
                scheme=QuantScheme(ignore=True),
                ignore_mode="upcast_bf16",
            ),
            OverrideRule(
                pattern="model.layers.0",
                transform=TransformConfig(method="hadamard", scope="unit_local", block_size=16, mode="auto_fuse_or_online"),
            ),
        ],
    )

    unit_cfg = {
        "default": resolve_unit_config(recipe, unit.name, unit.name),
        **{
            k[: -len(".weight")]: resolve_unit_config(recipe, unit.name, k[: -len(".weight")])
            for k in weights
            if k.endswith(".weight")
        },
    }
    backend = NativeRTNBackend()
    res = backend.quantize_unit(unit, weights, calib, unit_cfg, DistContext(), num_kv_heads=2, head_dim=16)

    packed_tensors, unit_meta = format_unit_tensors(res)
    assert "model.layers.0.self_attn.q_proj.weight_packed" in packed_tensors
    assert "model.layers.0.self_attn.q_proj.weight_shape" in packed_tensors
    assert "model.layers.0.self_attn.q_proj.weight" not in packed_tensors
    assert packed_tensors["model.layers.0.self_attn.q_proj.weight_packed"].dtype == torch.int32
    assert packed_tensors["model.layers.0.self_attn.q_proj.weight_shape"].dtype == torch.int64
    assert packed_tensors["model.layers.0.self_attn.k_proj.weight"].dtype == torch.int8
    assert packed_tensors["model.layers.0.self_attn.v_proj.weight"].dtype == torch.float8_e4m3fn
    assert packed_tensors["model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16

    out_dir = tmp_path / "out"
    src_cfg = {
        "model_type": "tiny_moe",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "torch_dtype": "bfloat16",
    }
    topo = ModelTopology(
        model_type="tiny_moe",
        num_layers=1,
        num_kv_heads=2,
        head_dim=16,
        hidden_size=64,
        is_mla=False,
        tie_word_embeddings=False,
        units=[unit],
    )
    exporter = ShardExporter(out_dir, src_cfg)
    shard_path = exporter.write_unit_shard(unit.name, packed_tensors, unit_meta)
    assert shard_path.exists()
    exporter.finalize(recipe, topo)

    report = validate_checkpoint(out_dir)
    assert report.ok is True, f"Expected valid checkpoint, errors: {report.errors}"
    assert report.errors == []

    exported_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = exported_cfg["quantization_config"]
    assert qcfg["quant_method"] == "compressed-tensors"
    formats = {g["format"] for g in qcfg["config_groups"].values()}
    assert {"pack-quantized", "int-quantized", "float-quantized", "dense"}.issubset(formats)
    assert "model.layers.0.mlp.gate" in qcfg["ignore"]
    assert qcfg["kv_cache_scheme"]["strategy"] == "head"
    assert len(qcfg["quantools_transforms"]) > 0

    index_data = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert all(p.startswith("shards/") for p in index_data["weight_map"].values())


def test_fp4_and_asym_int4_packing_with_kv_group_and_orthogonal_transform(tmp_path: Path) -> None:
    unit, weights = _make_mixed_unit_and_weights("model.layers.0", h=64, kv_dim=32, seed=29)
    calib = ActivationBatch(hidden_states=torch.randn(2, 8, 64, dtype=torch.bfloat16) * 0.1)

    recipe = Recipe(
        model_path=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out_fp4"),
        kv_cache=KVCacheConfig(bits=4, type="int", symmetric=False, strategy="group", group_size=8),
        defaults=QuantScheme(
            w_bits=4,
            w_type="float",
            w_float_dtype="fp4_e2m1",
            w_strategy="group",
            group_size=32,
        ),
        overrides=[
            OverrideRule(
                pattern="*.k_proj*",
                scheme=QuantScheme(w_bits=4, w_type="int", w_symmetric=False, w_strategy="group", group_size=32),
            ),
            OverrideRule(
                pattern="model.layers.0",
                transform=TransformConfig(
                    method="spinquant", scope="unit_local", block_size=16, steps=5, lr=1e-2
                ),
            ),
        ],
    )
    unit_cfg = {
        "default": resolve_unit_config(recipe, unit.name, unit.name),
        **{
            k[: -len(".weight")]: resolve_unit_config(recipe, unit.name, k[: -len(".weight")])
            for k in weights
            if k.endswith(".weight")
        },
    }
    res = NativeRTNBackend().quantize_unit(unit, weights, calib, unit_cfg, DistContext(), num_kv_heads=2, head_dim=16)
    tensors, meta = format_unit_tensors(res)

    # Verify FP4 pack-quantized layout is directly decodable by FP4Decoder
    q_packed = tensors["model.layers.0.self_attn.q_proj.weight_packed"]
    q_shape = tensors["model.layers.0.self_attn.q_proj.weight_shape"]
    q_scale = tensors["model.layers.0.self_attn.q_proj.weight_scale"]
    assert q_packed.dtype == torch.int32 and q_shape.dtype == torch.int64
    fp4_dec = DecoderRegistry().get("fp4")
    w_dec = fp4_dec.decode(q_packed, q_scale, None, {"weight_shape": q_shape.tolist(), "group_size": 32})
    assert w_dec.shape == (64, 64)
    assert torch.isfinite(w_dec.float()).all()

    # Asymmetric INT4 preserves weight_zero_point alongside weight_packed
    assert "model.layers.0.self_attn.k_proj.weight_zero_point" in tensors
    assert "model.layers.0.self_attn.k_proj.weight_packed" in tensors

    src_cfg = {
        "model_type": "tiny",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "torch_dtype": "bfloat16",
    }
    topo = ModelTopology(
        model_type="tiny",
        num_layers=1,
        num_kv_heads=2,
        head_dim=16,
        hidden_size=64,
        is_mla=False,
        tie_word_embeddings=False,
        units=[unit],
    )
    out_dir = tmp_path / "out_fp4"
    exp = ShardExporter(out_dir, src_cfg)
    exp.write_unit_shard(unit.name, tensors, meta)
    exp.finalize(recipe, topo)

    report = validate_checkpoint(out_dir)
    assert report.ok is True, f"Unexpected validation errors: {report.errors}"


def test_hotswap_preserves_untouched_shards_and_rejects_stage0_r1_diff(tmp_path: Path) -> None:
    out_dir = tmp_path / "ckpt"
    src_cfg = {
        "model_type": "tiny_dense",
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "torch_dtype": "bfloat16",
    }
    backend = NativeRTNBackend()
    units: list[LayerUnit] = []
    unit_weights: dict[str, dict[str, torch.Tensor]] = {}
    for i in range(4):
        uname = f"model.layers.{i}"
        w_key = f"{uname}.self_attn.q_proj.weight"
        w = torch.randn(32, 32, dtype=torch.bfloat16) * 0.05
        u = LayerUnit(index=i, name=uname, kind="decoder", tensor_refs={w_key: TensorRef(key=w_key, shard_file="s.safetensors")})
        units.append(u)
        unit_weights[uname] = {w_key: w}

    topo = ModelTopology(
        model_type="tiny_dense",
        num_layers=4,
        num_kv_heads=2,
        head_dim=16,
        hidden_size=32,
        is_mla=False,
        tie_word_embeddings=False,
        units=units,
    )
    r1_cfg = TransformConfig(method="quarot", scope="stage0_global", block_size=16, seed=7, mode="offline_only")
    recipe_v1 = Recipe(
        model_path=str(tmp_path / "src"),
        output_dir=str(out_dir),
        defaults=QuantScheme(w_bits=4, w_type="int", w_strategy="group", group_size=16),
        stage0_transform=r1_cfg,
    )

    exp1 = ShardExporter(out_dir, src_cfg)
    for u in units:
        cfg = ResolvedModuleConfig(unit_name=u.name, module_name=u.name, scheme=recipe_v1.defaults)
        res = backend.quantize_unit(u, unit_weights[u.name], None, cfg, DistContext())
        tensors, meta = format_unit_tensors(res)
        exp1.write_unit_shard(u.name, tensors, meta)
    exp1.finalize(recipe_v1, topo)

    shard_files = {u.name: out_dir / "shards" / f"unit_{u.name}.safetensors" for u in units}
    mtimes_before = {name: p.stat().st_mtime_ns for name, p in shard_files.items()}

    time.sleep(0.02)

    # Hot-swap only model.layers.2 to INT8 channel-wise while keeping Stage-0 R1 identical
    recipe_v2 = recipe_v1.model_copy(
        update={
            "overrides": [
                OverrideRule(
                    pattern="model.layers.2*",
                    scheme=QuantScheme(w_bits=8, w_type="int", w_strategy="channel"),
                )
            ]
        }
    )
    check_hotswap_compatibility(out_dir / "quantools_manifest.json", recipe_v2)

    u2 = units[2]
    cfg2 = resolve_unit_config(recipe_v2, u2.name, f"{u2.name}.self_attn.q_proj")
    res2 = backend.quantize_unit(u2, unit_weights[u2.name], None, cfg2, DistContext())
    tensors2, meta2 = format_unit_tensors(res2)

    exp2 = ShardExporter(out_dir, src_cfg)
    exp2.write_unit_shard(u2.name, tensors2, meta2)
    exp2.finalize(recipe_v2, topo)

    mtimes_after = {name: p.stat().st_mtime_ns for name, p in shard_files.items()}
    assert mtimes_after["model.layers.0"] == mtimes_before["model.layers.0"]
    assert mtimes_after["model.layers.1"] == mtimes_before["model.layers.1"]
    assert mtimes_after["model.layers.3"] == mtimes_before["model.layers.3"]
    assert mtimes_after["model.layers.2"] > mtimes_before["model.layers.2"]

    cfg_after = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    groups = cfg_after["quantization_config"]["config_groups"]
    all_targets = [t for g in groups.values() for t in g["targets"]]
    assert len(all_targets) == 4
    assert len(set(all_targets)) == 4
    assert set(all_targets) == {f"model.layers.{i}.self_attn.q_proj" for i in range(4)}

    index_after = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.2.self_attn.q_proj.weight" in index_after["weight_map"]
    assert "model.layers.2.self_attn.q_proj.weight_packed" not in index_after["weight_map"]
    assert validate_checkpoint(out_dir).ok is True

    # Stage-0 R1 change must be rejected on hot-swap
    recipe_bad_r1 = recipe_v2.model_copy(
        update={"stage0_transform": TransformConfig(method="quarot", scope="stage0_global", block_size=16, seed=99)}
    )
    with pytest.raises(ValueError, match="Stage-0|R1"):
        check_hotswap_compatibility(out_dir / "quantools_manifest.json", recipe_bad_r1)

    with pytest.raises(ValueError, match="Stage-0|R1"):
        ShardExporter(out_dir, src_cfg).finalize(recipe_bad_r1, topo)


def test_preserve_source_vs_upcast_bf16_on_block_fp8_and_fp4_ignore_layer(
    tiny_moe_fp8_dir: Path,
    tiny_moe_fp4_dir: Path,
    tmp_path: Path,
) -> None:
    topo_fp8 = parse_topology(tiny_moe_fp8_dir)
    src_cfg_fp8 = json.loads((tiny_moe_fp8_dir / "config.json").read_text(encoding="utf-8"))
    src_cfg_fp8_single = {**src_cfg_fp8, "num_hidden_layers": 1}
    unit_fp8 = topo_fp8.units[1]  # model.layers.0
    topo_fp8_single = ModelTopology(
        model_type=topo_fp8.model_type,
        num_layers=1,
        num_kv_heads=topo_fp8.num_kv_heads,
        head_dim=topo_fp8.head_dim,
        hidden_size=topo_fp8.hidden_size,
        is_mla=topo_fp8.is_mla,
        tie_word_embeddings=False,
        units=[unit_fp8],
    )
    dec_reg = DecoderRegistry()
    loader_fp8 = LazyShardLoader(tiny_moe_fp8_dir, topo_fp8, dec_reg)
    raw_fp8 = loader_fp8.load_unit_tensors(unit_fp8, decode=False)

    q_key = "model.layers.0.self_attn.q_proj.weight"
    q_stem = "model.layers.0.self_attn.q_proj"
    expected_fp8_bf16 = dec_reg.get("block_fp8").decode(
        raw_fp8[q_key], raw_fp8[f"{q_stem}.weight_scale_inv"], None, {"target_dtype": torch.bfloat16}
    )

    # Case A: preserve_source -> keeps weight_scale_inv verbatim and records in ignore / manifest
    raw_unit_result_keep = QuantizedUnitResult(
        unit_name=unit_fp8.name,
        tensors=dict(raw_fp8),
        config_groups=[
            {
                "group_name": f"{unit_fp8.name}:group_0",
                "targets": [q_stem],
                "format": "dense",
                "weights": {"ignore": True},
                "ignore_mode": "preserve_source",
            }
        ],
        ignore_mode="preserve_source",
    )
    tensors_keep, meta_keep = format_unit_tensors(raw_unit_result_keep)
    assert tensors_keep[q_key].dtype == torch.float8_e4m3fn
    assert f"{q_stem}.weight_scale_inv" in tensors_keep

    recipe_keep = Recipe(
        model_path=str(tiny_moe_fp8_dir),
        output_dir=str(tmp_path / "out_keep"),
        ignore_mode="preserve_source",
        overrides=[OverrideRule(pattern="*self_attn.q_proj*", scheme=QuantScheme(ignore=True), ignore_mode="preserve_source")],
    )
    out_keep = tmp_path / "out_keep"
    exp_keep = ShardExporter(out_keep, src_cfg_fp8_single)
    exp_keep.write_unit_shard(unit_fp8.name, tensors_keep, meta_keep)
    exp_keep.finalize(recipe_keep, topo_fp8_single)

    rep_keep = validate_checkpoint(out_keep)
    assert rep_keep.ok is True, f"Expected valid preserve_source checkpoint, got errors: {rep_keep.errors}"
    keep_cfg = json.loads((out_keep / "config.json").read_text(encoding="utf-8"))
    assert q_stem in keep_cfg["quantization_config"]["ignore"]
    keep_manifest = json.loads((out_keep / "quantools_manifest.json").read_text(encoding="utf-8"))
    assert any(
        rec["target"] == q_stem and rec["ignore_mode"] == "preserve_source"
        for rec in keep_manifest["ignore_records"]
    )

    # Case B: raw Block-FP8 -> format_unit_tensors with ignore_mode="upcast_bf16" decodes via BlockFP8Decoder
    raw_unit_result_upcast = QuantizedUnitResult(
        unit_name=unit_fp8.name,
        tensors=dict(raw_fp8),
        config_groups=[
            {
                "group_name": f"{unit_fp8.name}:group_0",
                "targets": [q_stem],
                "format": "dense",
                "weights": {"ignore": True},
                "ignore_mode": "upcast_bf16",
            }
        ],
        ignore_mode="upcast_bf16",
    )
    tensors_upcast, meta_upcast = format_unit_tensors(raw_unit_result_upcast)
    assert tensors_upcast[q_key].dtype == torch.bfloat16
    assert f"{q_stem}.weight_scale_inv" not in tensors_upcast
    assert torch.allclose(tensors_upcast[q_key].float(), expected_fp8_bf16.float(), atol=1e-4, rtol=1e-4)

    recipe_upcast = Recipe(
        model_path=str(tiny_moe_fp8_dir),
        output_dir=str(tmp_path / "out_upcast"),
        ignore_mode="upcast_bf16",
        overrides=[OverrideRule(pattern="*self_attn.q_proj*", scheme=QuantScheme(ignore=True), ignore_mode="upcast_bf16")],
    )
    out_upcast = tmp_path / "out_upcast"
    exp_upcast = ShardExporter(out_upcast, src_cfg_fp8_single)
    exp_upcast.write_unit_shard(unit_fp8.name, tensors_upcast, meta_upcast)
    exp_upcast.finalize(recipe_upcast, topo_fp8_single)

    rep_up = validate_checkpoint(out_upcast)
    assert rep_up.ok is True, f"Expected valid upcast_bf16 checkpoint, got errors: {rep_up.errors}"
    up_index = json.loads((out_upcast / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert f"{q_stem}.weight_scale_inv" not in up_index["weight_map"]
    shard_up = out_upcast / up_index["weight_map"][q_key]
    with safe_open(shard_up, framework="pt", device="cpu") as f:
        assert f"{q_stem}.weight_scale_inv" not in f.keys()
        assert f.get_tensor(q_key).dtype == torch.bfloat16

    # Case C: raw native FP4 (uint8 packed + weight_scale AND int32 weight_packed + weight_shape + weight_scale) -> upcast_bf16
    topo_fp4 = parse_topology(tiny_moe_fp4_dir)
    loader_fp4 = LazyShardLoader(tiny_moe_fp4_dir, topo_fp4, dec_reg)
    unit_fp4 = topo_fp4.units[1]
    raw_fp4 = loader_fp4.load_unit_tensors(unit_fp4, decode=False)
    expected_fp4_bf16 = dec_reg.get("kimi_fp4").decode(
        raw_fp4[q_key], raw_fp4[f"{q_stem}.weight_scale"], None, {"target_dtype": torch.bfloat16, "group_size": 32}
    )

    # Subcase C1: uint8 packed + weight_scale
    res_fp4_u8 = QuantizedUnitResult(
        unit_name=unit_fp4.name,
        tensors={
            q_key: raw_fp4[q_key],
            f"{q_stem}.weight_scale": raw_fp4[f"{q_stem}.weight_scale"],
        },
        config_groups=[
            {
                "group_name": f"{unit_fp4.name}:group_0",
                "targets": [q_stem],
                "format": "dense",
                "weights": {"ignore": True},
                "ignore_mode": "upcast_bf16",
            }
        ],
        ignore_mode="upcast_bf16",
    )
    t_fp4_u8, _ = format_unit_tensors(res_fp4_u8)
    assert t_fp4_u8[q_key].dtype == torch.bfloat16
    assert f"{q_stem}.weight_scale" not in t_fp4_u8
    assert torch.allclose(t_fp4_u8[q_key].float(), expected_fp4_bf16.float(), atol=1e-4, rtol=1e-4)

    # Subcase C2: int32 weight_packed + weight_shape + weight_scale
    codes_u8 = torch.stack(
        (raw_fp4[q_key] & 0x0F, (raw_fp4[q_key] >> 4) & 0x0F), dim=-1
    ).reshape(128, 128)
    wp_int32, ws_int64 = pack_int4_to_int32(codes_u8, signed=False)
    res_fp4_i32 = QuantizedUnitResult(
        unit_name=unit_fp4.name,
        tensors={
            f"{q_stem}.weight_packed": wp_int32,
            f"{q_stem}.weight_shape": ws_int64,
            f"{q_stem}.weight_scale": raw_fp4[f"{q_stem}.weight_scale"],
        },
        config_groups=[
            {
                "group_name": f"{unit_fp4.name}:group_0",
                "targets": [q_stem],
                "format": "dense",
                "weights": {"ignore": True},
                "ignore_mode": "upcast_bf16",
            }
        ],
        ignore_mode="upcast_bf16",
    )
    t_fp4_i32, _ = format_unit_tensors(res_fp4_i32)
    assert t_fp4_i32[q_key].dtype == torch.bfloat16
    assert f"{q_stem}.weight_packed" not in t_fp4_i32
    assert f"{q_stem}.weight_shape" not in t_fp4_i32
    assert f"{q_stem}.weight_scale" not in t_fp4_i32
    assert torch.allclose(t_fp4_i32[q_key].float(), expected_fp4_bf16.float(), atol=1e-4, rtol=1e-4)


def test_validator_catches_nan_bad_kv_shape_and_overlapping_groups(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "bad_ckpt"
    shards_dir = ckpt_dir / "shards"
    shards_dir.mkdir(parents=True)

    # Inject NaN tensor + bad head k_scale shape (expected (2,), got (4,))
    bad_weight = torch.zeros((16, 16), dtype=torch.bfloat16)
    bad_weight[0, 0] = float("nan")
    bad_k_scale = torch.ones((4,), dtype=torch.float32)  # num_kv_heads is 2!
    v_scale = torch.ones((2,), dtype=torch.float32)

    shard_rel = "shards/unit_model.layers.0.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": bad_weight,
            "model.layers.0.self_attn.q_proj.weight_scale": torch.ones((16, 1), dtype=torch.float32),
            "model.layers.0.self_attn.k_scale": bad_k_scale,
            "model.layers.0.self_attn.v_scale": v_scale,
        },
        ckpt_dir / shard_rel,
    )
    index_data = {
        "metadata": {"total_size": 100},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": shard_rel,
            "model.layers.0.self_attn.q_proj.weight_scale": shard_rel,
            "model.layers.0.self_attn.k_scale": shard_rel,
            "model.layers.0.self_attn.v_scale": shard_rel,
        },
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")

    cfg = {
        "model_type": "tiny",
        "hidden_size": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "targets": ["model.layers.0.self_attn.q_proj"],
                    "format": "int-quantized",
                },
                "group_1": {
                    "targets": ["model.layers.0.self_attn.q_proj"],  # overlap!
                    "format": "float-quantized",
                },
            },
            "ignore": [],
            "kv_cache_scheme": {
                "num_bits": 8,
                "type": "float",
                "float_dtype": "fp8_e4m3",
                "symmetric": True,
                "dynamic": False,
                "strategy": "head",
                "num_kv_heads": 2,
                "head_dim": 4,
            },
            "quantools_transforms": [],
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    report = validate_checkpoint(ckpt_dir)
    assert isinstance(report, ValidationReport)
    assert report.ok is False
    joined = "\n".join(report.errors)
    assert "NaN" in joined or "non-finite" in joined
    assert "k_scale" in joined
    assert "overlap" in joined.lower() or "conflict" in joined.lower() or "q_proj" in joined


def test_validator_catches_dynamic_kv_static_tensor_missing_shard_and_dangling_orthogonal(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "bad_ckpt2"
    shards_dir = ckpt_dir / "shards"
    shards_dir.mkdir(parents=True)

    shard0_rel = "shards/unit_0.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.k_scale": torch.ones((2, 8), dtype=torch.float32),  # illegal static tensor under dynamic block KV!
        },
        ckpt_dir / shard0_rel,
    )
    index_data = {
        "metadata": {"total_size": 64},
        "weight_map": {
            "model.layers.0.self_attn.k_scale": shard0_rel,
            "model.layers.1.self_attn.q_proj.weight": "shards/unit_1_missing.safetensors",
        },
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    cfg = {
        "model_type": "tiny",
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {},
            "ignore": [],
            "kv_cache_scheme": {
                "num_bits": 8,
                "type": "float",
                "dynamic": True,
                "strategy": "block",
                "block_shape": [16, 4],
                "num_kv_heads": 2,
                "head_dim": 8,
            },
            "quantools_transforms": [
                {
                    "target": "lm_head",
                    "location": "input",
                    "type": "orthogonal",
                    "weight_key": "lm_head.input_rotation",  # missing from weight_map!
                    "scope": "unit_local",
                }
            ],
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    report = CheckpointValidator().validate(ckpt_dir)
    assert report.ok is False
    joined = "\n".join(report.errors)
    assert "unit_1_missing.safetensors" in joined
    assert "k_scale" in joined
    assert "lm_head.input_rotation" in joined


def test_exporter_missing_units_and_validator_structural_integrity_checks(tmp_path: Path) -> None:
    # 1. ShardExporter.finalize rejects missing topology units unless allow_partial=True
    u0 = LayerUnit(index=0, name="model.layers.0", kind="decoder")
    u1 = LayerUnit(index=1, name="model.layers.1", kind="decoder")
    topo2 = ModelTopology(
        model_type="tiny",
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        hidden_size=16,
        is_mla=False,
        tie_word_embeddings=False,
        units=[u0, u1],
    )
    recipe = Recipe(model_path=str(tmp_path / "src"), output_dir=str(tmp_path / "partial_ckpt"))
    src_cfg = {"model_type": "tiny", "hidden_size": 16, "num_hidden_layers": 2}
    exp = ShardExporter(tmp_path / "partial_ckpt", src_cfg)
    exp.write_unit_shard(
        u0.name,
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros((16, 16), dtype=torch.bfloat16),
            "model.layers.0.mlp.gate.weight": torch.zeros((4, 16), dtype=torch.bfloat16),
        },
        {
            "config_groups": {
                "g0": {"targets": ["model.layers.0.self_attn.q_proj"], "format": "dense"},
                "g1": {"targets": ["model.layers.0.mlp.gate"], "format": "dense"},
            }
        },
    )
    with pytest.raises(ValueError, match="model.layers.1"):
        exp.finalize(recipe, topo2)
    exp.finalize(recipe, topo2, allow_partial=True)

    # 2. Validator catches: unindexed shard keys, dangling ignore entries, missing decoder layers, prefix overlap
    ckpt = tmp_path / "bad_struct"
    shards = ckpt / "shards"
    shards.mkdir(parents=True)
    shard_rel = "shards/unit_model.layers.0.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.ones((8, 8), dtype=torch.int8),
            "model.layers.0.self_attn.q_proj.weight_scale": torch.ones((8, 1), dtype=torch.float32),
            "model.layers.0.mlp.gate.weight": torch.ones((4, 8), dtype=torch.bfloat16),
            "model.layers.0.mlp.gate_proj.weight": torch.ones((8, 8), dtype=torch.bfloat16),
            "model.layers.0.unindexed_stray.weight": torch.ones((4, 4), dtype=torch.bfloat16),
        },
        ckpt / shard_rel,
    )
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 128},
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.weight": shard_rel,
                    "model.layers.0.self_attn.q_proj.weight_scale": shard_rel,
                    "model.layers.0.mlp.gate.weight": shard_rel,
                    "model.layers.0.mlp.gate_proj.weight": shard_rel,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
                "hidden_size": 8,
                "num_hidden_layers": 2,  # layer 1 missing!
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g_attn0": {"targets": ["model.layers.0.self_attn"], "format": "int-quantized"},
                        "g_qproj": {"targets": ["model.layers.0.self_attn.q_proj"], "format": "int-quantized"},
                        "g_gate": {"targets": ["model.layers.0.mlp.gate"], "format": "dense"},
                        "g_gate_proj": {"targets": ["model.layers.0.mlp.gate_proj"], "format": "dense"},
                    },
                    "ignore": ["model.layers.0.mlp.gate", "model.layers.99.nonexistent"],
                    "kv_cache_scheme": None,
                    "quantools_transforms": [],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rep = validate_checkpoint(ckpt)
    assert rep.ok is False
    err_text = "\n".join(rep.errors)
    assert "unindexed_stray.weight" in err_text
    assert "model.layers.99.nonexistent" in err_text
    assert "layers.1" in err_text
    assert "model.layers.0.self_attn" in err_text and "model.layers.0.self_attn.q_proj" in err_text
    # gate vs gate_proj must NOT trigger a false-positive prefix overlap
    assert "gate_proj" not in err_text

    # Also verify reverse-order prefix overlap (child before parent) is caught in exporter
    with pytest.raises(ValueError, match="self_attn"):
        format_unit_tensors(
            QuantizedUnitResult(
                unit_name="model.layers.0",
                tensors={},
                config_groups=[
                    {"group_name": "g_child", "targets": ["model.layers.0.self_attn.q_proj"], "format": "dense"},
                    {"group_name": "g_parent", "targets": ["model.layers.0.self_attn"], "format": "dense"},
                ],
            )
        )


def test_qat_protocols_contract_with_recipe_and_quantized_unit_result() -> None:
    class DummyFakeQuant:
        def __init__(self, scheme: QuantScheme) -> None:
            self.scheme = scheme

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def fake_quantize_weight(self, weight: torch.Tensor) -> torch.Tensor:
            return weight

        def freeze_quantized_tensors(self, module_prefix: str) -> dict[str, torch.Tensor]:
            return {f"{module_prefix}.weight": torch.zeros((4, 4), dtype=torch.bfloat16)}

    class DummyQATExecutor:
        name = "dummy_qat"

        def prepare_unit(
            self,
            unit: LayerUnit,
            weights: dict[str, torch.Tensor],
            recipe: Recipe,
            dist_ctx: DistContext | None = None,
        ) -> dict[str, FakeQuantModule]:
            return {unit.name: DummyFakeQuant(recipe.defaults)}

        def train_unit(
            self,
            unit: LayerUnit,
            weights: dict[str, torch.Tensor],
            calib_inputs: ActivationBatch | None,
            recipe: Recipe,
            dist_ctx: DistContext | None = None,
            **kwargs: Any,
        ) -> QuantizedUnitResult:
            return QuantizedUnitResult(unit_name=unit.name, tensors=dict(weights), config_groups=[])

        def run_qat(
            self,
            recipe: Recipe,
            topology: ModelTopology,
            dist_ctx: DistContext | None = None,
            **kwargs: Any,
        ) -> dict[str, QuantizedUnitResult]:
            return {}

    fq = DummyFakeQuant(QuantScheme())
    ex = DummyQATExecutor()
    assert isinstance(fq, FakeQuantModule)
    assert isinstance(ex, QATExecutor)
