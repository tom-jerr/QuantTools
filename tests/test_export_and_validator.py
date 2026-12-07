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
    # 1. Direct INT4 pack/unpack roundtrip: signed [-8, 7], non-divisible cols, and unsigned [0, 15]
    q_signed = torch.randint(-8, 8, (17, 37), dtype=torch.int8)
    packed_s, shape_s = pack_int4_to_int32(q_signed)
    assert packed_s.dtype == torch.int32
    assert packed_s.shape == (17, math.ceil(37 / 8))
    assert shape_s.dtype == torch.int64
    assert shape_s.tolist() == [17, 37]
    unpacked_s = unpack_int32_to_int4(packed_s, shape_s)
    assert unpacked_s.dtype == torch.int8
    assert torch.equal(unpacked_s, q_signed)

    q_unsigned = torch.randint(0, 16, (9, 26), dtype=torch.uint8)
    packed_u, shape_u = pack_int4_to_int32(q_unsigned)
    assert packed_u.dtype == torch.int32
    assert packed_u.shape == (9, math.ceil(26 / 8))
    unpacked_u = unpack_int32_to_int4(packed_u, shape_u, signed=False)
    assert torch.equal(unpacked_u.to(torch.uint8), q_unsigned)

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


def test_preserve_source_vs_upcast_bf16_on_block_fp8_ignore_layer(tiny_moe_fp8_dir: Path, tmp_path: Path) -> None:
    topo = parse_topology(tiny_moe_fp8_dir)
    src_cfg = json.loads((tiny_moe_fp8_dir / "config.json").read_text(encoding="utf-8"))
    loader = LazyShardLoader(tiny_moe_fp8_dir, topo, DecoderRegistry())
    unit = topo.units[1]  # model.layers.0
    backend = NativeRTNBackend()

    # Case A: preserve_source -> keeps weight_scale_inv verbatim and records in ignore / manifest
    raw_weights = loader.load_unit_tensors(unit, decode=False)
    recipe_keep = Recipe(
        model_path=str(tiny_moe_fp8_dir),
        output_dir=str(tmp_path / "out_keep"),
        ignore_mode="preserve_source",
        overrides=[
            OverrideRule(
                pattern="*self_attn.q_proj*",
                scheme=QuantScheme(ignore=True),
                ignore_mode="preserve_source",
            )
        ],
    )
    cfg_keep = {
        "default": resolve_unit_config(recipe_keep, unit.name, unit.name),
        "model.layers.0.self_attn.q_proj": resolve_unit_config(
            recipe_keep, unit.name, "model.layers.0.self_attn.q_proj"
        ),
    }
    res_keep = backend.quantize_unit(unit, raw_weights, None, cfg_keep, DistContext())
    tensors_keep, meta_keep = format_unit_tensors(res_keep)
    assert "model.layers.0.self_attn.q_proj.weight" in tensors_keep
    assert tensors_keep["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in tensors_keep

    out_keep = tmp_path / "out_keep"
    exp_keep = ShardExporter(out_keep, src_cfg)
    exp_keep.write_unit_shard(unit.name, tensors_keep, meta_keep)
    exp_keep.finalize(recipe_keep, topo)

    assert validate_checkpoint(out_keep).ok is True
    keep_cfg = json.loads((out_keep / "config.json").read_text(encoding="utf-8"))
    assert "model.layers.0.self_attn.q_proj" in keep_cfg["quantization_config"]["ignore"]
    keep_manifest = json.loads((out_keep / "quantools_manifest.json").read_text(encoding="utf-8"))
    assert any(rec["target"] == "model.layers.0.self_attn.q_proj" and rec["ignore_mode"] == "preserve_source" for rec in keep_manifest["ignore_records"])

    # Case B: upcast_bf16 -> clean BF16 weight with NO stale weight_scale_inv
    recipe_upcast = Recipe(
        model_path=str(tiny_moe_fp8_dir),
        output_dir=str(tmp_path / "out_upcast"),
        ignore_mode="upcast_bf16",
        overrides=[
            OverrideRule(
                pattern="*self_attn.q_proj*",
                scheme=QuantScheme(ignore=True),
                ignore_mode="upcast_bf16",
            )
        ],
    )
    cfg_upcast = {
        "default": resolve_unit_config(recipe_upcast, unit.name, unit.name),
        "model.layers.0.self_attn.q_proj": resolve_unit_config(
            recipe_upcast, unit.name, "model.layers.0.self_attn.q_proj"
        ),
    }
    # Even if raw_weights (including weight_scale_inv) are fed with upcast_bf16, exporter must write clean BF16 with no stale weight_scale_inv
    res_upcast = backend.quantize_unit(unit, raw_weights, None, cfg_upcast, DistContext())
    tensors_upcast, meta_upcast = format_unit_tensors(res_upcast)
    assert tensors_upcast["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" not in tensors_upcast

    out_upcast = tmp_path / "out_upcast"
    exp_upcast = ShardExporter(out_upcast, src_cfg)
    exp_upcast.write_unit_shard(unit.name, tensors_upcast, meta_upcast)
    exp_upcast.finalize(recipe_upcast, topo)

    assert validate_checkpoint(out_upcast).ok is True
    up_index = json.loads((out_upcast / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" not in up_index["weight_map"]
    shard_up = out_upcast / up_index["weight_map"]["model.layers.0.self_attn.q_proj.weight"]
    with safe_open(shard_up, framework="pt", device="cpu") as f:
        assert "model.layers.0.self_attn.q_proj.weight_scale_inv" not in f.keys()
        assert f.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype == torch.bfloat16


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
