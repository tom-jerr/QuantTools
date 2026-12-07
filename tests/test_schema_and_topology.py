from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from quantools.schema.recipe import (
    EvalGateConfig,
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    TransformConfig,
    load_recipe,
    resolve_unit_config,
    save_recipe,
)
from quantools.schema.types import (
    ActivationBatch,
    DistContext,
    LayerUnit,
    QuantizedUnitResult,
    TensorRef,
    UnitMetrics,
)
from quantools.topology.adapter import ModelTopology, parse_topology


def test_recipe_roundtrip_and_override_resolution(tmp_path: Path) -> None:
    recipe = Recipe(
        model_path="/models/tiny-moe",
        output_dir="/runs/out",
        defaults=QuantScheme(
            backend="llm_compressor",
            algorithm="gptq",
            w_bits=4,
            w_type="int",
            a_bits=8,
            a_type="int",
            group_size=128,
        ),
        kv_cache=KVCacheConfig(
            bits=8,
            type="float",
            float_dtype="fp8_e4m3",
            strategy="head",
            hook_point="post_rope",
        ),
        stage0_transform=TransformConfig(
            method="hadamard",
            scope="stage0_global",
            block_size=64,
            mode="offline_only",
        ),
        overrides=[
            OverrideRule(
                pattern="*.mlp.gate",
                scheme=QuantScheme(ignore=True),
                reason="Keep MoE router in source precision",
            ),
            OverrideRule(
                pattern="lm_head",
                scheme=QuantScheme(backend="native_rtn", algorithm="rtn", w_bits=8, a_bits=8),
                transform=TransformConfig(method="hadamard", scope="unit_local", block_size=64),
                reason="High mu-ratio on lm_head",
            ),
            OverrideRule(
                pattern="model.layers.2.mlp.experts.*",
                scheme=QuantScheme(backend="auto_round", algorithm="autoround", w_bits=4, group_size=64),
                reason="Layer 2 experts high output error",
            ),
            OverrideRule(
                pattern="model.layers.2.mlp.experts.1",
                scheme=QuantScheme(w_bits=8),
                reason="More specific override wins in order",
            ),
        ],
        eval_gate=EvalGateConfig(max_drop=0.015),
    )

    assert recipe.storage == "rank0_scatter_gather"
    assert recipe.passthrough_mtp == "copy"
    assert recipe.ignore_mode == "preserve_source"
    assert recipe.error_propagation is True
    assert recipe.forward_mode == "layer_stream"

    # All 6 KV strategies and both hook points must validate cleanly
    for strat in ("tensor", "token", "head", "channel", "group", "block"):
        kv = KVCacheConfig(
            strategy=strat,
            group_size=32 if strat == "group" else None,
            block_shape=[16, 32] if strat == "block" else None,
            hook_point="pre_rope" if strat == "tensor" else "post_rope",
        )
        assert kv.strategy == strat

    recipe_path = tmp_path / "recipe.yaml"
    save_recipe(recipe, recipe_path, comments={"lm_head": "High mu-ratio detected"})
    assert "# High mu-ratio detected" in recipe_path.read_text()

    loaded = load_recipe(recipe_path)
    assert loaded.model_path == recipe.model_path
    assert loaded.kv_cache.strategy == "head"
    assert loaded.stage0_transform is not None
    assert loaded.stage0_transform.scope == "stage0_global"
    assert len(loaded.overrides) == 4

    # Glob resolution precedence
    r_gate = resolve_unit_config(loaded, "model.layers.0", "model.layers.0.mlp.gate")
    assert r_gate.scheme.ignore is True
    assert r_gate.ignore_mode == "preserve_source"

    r_lm = resolve_unit_config(loaded, "lm_head", "lm_head")
    assert r_lm.scheme.backend == "native_rtn"
    assert r_lm.scheme.w_bits == 8
    assert r_lm.transform is not None and r_lm.transform.block_size == 64

    r_exp0 = resolve_unit_config(loaded, "model.layers.2", "model.layers.2.mlp.experts.0")
    assert r_exp0.scheme.backend == "auto_round"
    assert r_exp0.scheme.group_size == 64

    r_exp1 = resolve_unit_config(loaded, "model.layers.2", "model.layers.2.mlp.experts.1")
    assert r_exp1.scheme.w_bits == 8  # later matching rule overrides earlier matching rule

    r_default = resolve_unit_config(loaded, "model.layers.1", "model.layers.1.self_attn.q_proj")
    assert r_default.scheme.algorithm == "gptq"
    assert r_default.scheme.w_bits == 4


def test_parse_topology_moe_with_mtp_copy_and_drop(tiny_moe_bf16_dir: Path) -> None:
    topo_copy = parse_topology(tiny_moe_bf16_dir, passthrough_mtp="copy")
    assert isinstance(topo_copy, ModelTopology)
    assert topo_copy.num_layers == 4
    assert topo_copy.hidden_size == 128
    assert topo_copy.num_kv_heads == 2
    assert topo_copy.head_dim == 32
    assert topo_copy.is_mla is False
    assert topo_copy.tie_word_embeddings is False
    assert [u.kind for u in topo_copy.units] == [
        "embed",
        "decoder",
        "decoder",
        "decoder",
        "decoder",
        "final_norm",
        "lm_head",
    ]
    assert len(topo_copy.units[1].moe_experts) == 4
    assert len(topo_copy.mtp_refs) == 3  # model.layers.4.* captured in mtp_refs
    assert all(k.startswith("model.layers.4.") for k in topo_copy.mtp_refs)

    topo_drop = parse_topology(tiny_moe_bf16_dir, passthrough_mtp="drop")
    assert topo_drop.mtp_refs == {}


def test_parse_topology_detects_tied_lm_head(tiny_dense_tied_dir: Path) -> None:
    topo = parse_topology(tiny_dense_tied_dir)
    assert topo.tie_word_embeddings is True
    lm_head = next(u for u in topo.units if u.kind == "lm_head")
    assert lm_head.tied_to == "model.embed_tokens.weight"
    assert lm_head.tensor_refs == {}


def test_parse_topology_fp8_and_fp4_pair_scales(tiny_moe_fp8_dir: Path, tiny_moe_fp4_dir: Path) -> None:
    topo_fp8 = parse_topology(tiny_moe_fp8_dir)
    q_ref = topo_fp8.units[1].tensor_refs["model.layers.0.self_attn.q_proj.weight"]
    assert q_ref.source_format == "block_fp8"
    assert q_ref.scale_key == "model.layers.0.self_attn.q_proj.weight_scale_inv"
    exp_ref = topo_fp8.units[1].moe_experts[0]["model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert exp_ref.source_format == "block_fp8"
    assert exp_ref.scale_key == "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
    gate_ref = topo_fp8.units[1].tensor_refs["model.layers.0.mlp.gate.weight"]
    assert gate_ref.source_format == "bf16"
    assert gate_ref.scale_key is None

    topo_fp4 = parse_topology(tiny_moe_fp4_dir)
    q_fp4 = topo_fp4.units[1].tensor_refs["model.layers.0.self_attn.q_proj.weight"]
    assert q_fp4.source_format == "kimi_fp4"
    assert q_fp4.scale_key == "model.layers.0.self_attn.q_proj.weight_scale"


def test_parse_topology_single_safetensors_and_mla(tmp_path: Path) -> None:
    model_dir = tmp_path / "single_mla"
    model_dir.mkdir()
    tensors = {
        "model.embed_tokens.weight": torch.zeros(32, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.zeros(32, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(32, 64, dtype=torch.bfloat16),
    }
    save_file(tensors, model_dir / "model.safetensors")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "hidden_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "tie_word_embeddings": False,
            }
        )
    )
    topo = parse_topology(model_dir)
    assert topo.is_mla is True
    assert topo.head_dim == 16
    assert [u.kind for u in topo.units] == ["embed", "decoder", "final_norm", "lm_head"]
    assert topo.units[1].tensor_refs["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"].shard_file == "model.safetensors"

    # DeepSeek-V3/R1 style MLA config without head_dim must use v_head_dim and expose MLA dims.
    v3_dir = tmp_path / "deepseek_v3_cfg"
    v3_dir.mkdir()
    save_file(tensors, v3_dir / "model.safetensors")
    (v3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "hidden_size": 96,  # 96 // 4 = 24 != v_head_dim (16)!
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "kv_lora_rank": 32,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 8,
                "v_head_dim": 16,
                "num_experts_per_tok": 2,
                "tie_word_embeddings": False,
            }
        )
    )
    v3_topo = parse_topology(v3_dir)
    assert v3_topo.is_mla is True
    assert v3_topo.head_dim == 16
    assert v3_topo.kv_lora_rank == 32
    assert v3_topo.qk_nope_head_dim == 16
    assert v3_topo.qk_rope_head_dim == 8
    assert v3_topo.v_head_dim == 16
    assert v3_topo.num_attention_heads == 4


def test_core_dataclasses_instantiation() -> None:
    batch = ActivationBatch(hidden_states=torch.zeros(2, 4, 8))
    res = QuantizedUnitResult(unit_name="model.layers.0", tensors={}, config_groups=[])
    metrics = UnitMetrics(
        unit_name="model.layers.0",
        mu_ratio_max_mean=1.2,
        mu_ratio_p999_mean=1.1,
        kurtosis=3.0,
        weight_rel_l2=0.01,
        weight_sqnr_db=30.0,
        output_mse=0.001,
        output_cosine=0.999,
        output_sqnr_db=28.0,
    )
    dist = DistContext()
    assert batch.hidden_states.shape == (2, 4, 8)
    assert res.online_transforms == []
    assert metrics.submodule_metrics == {}
    assert dist.world_size == 1 and dist.device == torch.device("cpu")
