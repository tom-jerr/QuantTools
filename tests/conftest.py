from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _quantize_block_fp8(w: torch.Tensor, block_size: tuple[int, int] = (128, 128)) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to float8_e4m3fn with block-wise weight_scale_inv."""
    m, n = w.shape
    bm, bn = block_size
    gm = math.ceil(m / bm)
    gn = math.ceil(n / bn)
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


def _quantize_kimi_fp4(w: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to packed uint8 E2M1 FP4 + group weight_scale."""
    m, n = w.shape
    if n % group_size != 0:
        raise ValueError(f"Columns ({n}) must be divisible by group_size ({group_size})")
    w_f32 = w.to(torch.float32).reshape(m, n // group_size, group_size)
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 6.0).squeeze(-1).to(torch.bfloat16)
    normed = w_f32 / scale.to(torch.float32).unsqueeze(-1)
    sign = (normed < 0).to(torch.uint8)
    abs_val = normed.abs().unsqueeze(-1)
    mag_idx = (abs_val - _E2M1_POS).abs().argmin(dim=-1).to(torch.uint8)
    # Zero has canonical positive sign bit
    sign = torch.where(mag_idx == 0, torch.zeros_like(sign), sign)
    codes = ((sign << 3) | mag_idx).reshape(m, n)
    low = codes[:, 0::2]
    high = codes[:, 1::2]
    packed = (low & 0x0F) | ((high & 0x0F) << 4)
    return packed.to(torch.uint8), scale


def _build_tiny_moe_tensors(seed: int = 42) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    h, inter, kv_dim, vocab, n_experts = 128, 128, 64, 256, 4

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": randn(vocab, h),
    }

    for layer_idx in range(4):
        p = f"model.layers.{layer_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = randn(h, h)
        tensors[f"{p}.self_attn.k_proj.weight"] = randn(kv_dim, h)
        tensors[f"{p}.self_attn.v_proj.weight"] = randn(kv_dim, h)
        tensors[f"{p}.self_attn.o_proj.weight"] = randn(h, h)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate.weight"] = randn(n_experts, h)
        tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = randn(h, inter)
        for e in range(n_experts):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = randn(h, inter)

    # MTP layer (layer_idx == 4 >= num_hidden_layers == 4)
    p_mtp = "model.layers.4"
    tensors[f"{p_mtp}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    tensors[f"{p_mtp}.eh_proj.weight"] = randn(h, h * 2)
    tensors[f"{p_mtp}.shared_head.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)

    tensors["model.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = randn(vocab, h)
    return tensors


def _write_sharded_model(
    out_dir: Path,
    tensors: dict[str, torch.Tensor],
    config: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(tensors.keys())
    mid = len(keys) // 2
    shard1_keys = keys[:mid]
    shard2_keys = keys[mid:]

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"

    save_file({k: tensors[k] for k in shard1_keys}, out_dir / shard1_name)
    save_file({k: tensors[k] for k in shard2_keys}, out_dir / shard2_name)

    weight_map = {k: shard1_name for k in shard1_keys}
    weight_map.update({k: shard2_name for k in shard2_keys})
    index_data = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    return out_dir


def _base_moe_config(quantization_config: dict | None = None) -> dict:
    cfg = {
        "model_type": "tiny_moe",
        "hidden_size": 128,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "num_routed_experts": 4,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "num_nextn_predict_layers": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    if quantization_config is not None:
        cfg["quantization_config"] = quantization_config
    return cfg


def _is_quantizable_linear(key: str) -> bool:
    if not key.endswith(".weight"):
        return False
    if key.startswith("model.layers.4."):
        return False
    if "layernorm" in key or key.endswith("model.norm.weight"):
        return False
    if key in ("model.embed_tokens.weight", "lm_head.weight"):
        return False
    if key.endswith(".mlp.gate.weight"):
        return False
    return True


@pytest.fixture
def tiny_moe_bf16_dir(tmp_path: Path) -> Path:
    tensors = _build_tiny_moe_tensors(seed=42)
    return _write_sharded_model(tmp_path / "tiny_moe_bf16", tensors, _base_moe_config())


@pytest.fixture
def tiny_moe_fp8_dir(tmp_path: Path) -> Path:
    bf16_tensors = _build_tiny_moe_tensors(seed=43)
    fp8_tensors: dict[str, torch.Tensor] = {}
    for k, v in bf16_tensors.items():
        if _is_quantizable_linear(k):
            q, s_inv = _quantize_block_fp8(v, (128, 128))
            fp8_tensors[k] = q
            fp8_tensors[f"{k}_scale_inv"] = s_inv
        else:
            fp8_tensors[k] = v
    qcfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    return _write_sharded_model(tmp_path / "tiny_moe_fp8", fp8_tensors, _base_moe_config(qcfg))


@pytest.fixture
def tiny_moe_fp4_dir(tmp_path: Path) -> Path:
    bf16_tensors = _build_tiny_moe_tensors(seed=44)
    fp4_tensors: dict[str, torch.Tensor] = {}
    for k, v in bf16_tensors.items():
        if _is_quantizable_linear(k):
            packed, scale = _quantize_kimi_fp4(v, group_size=32)
            fp4_tensors[k] = packed
            fp4_tensors[f"{k}_scale"] = scale
        else:
            fp4_tensors[k] = v
    qcfg = {"quant_method": "fp4", "format": "kimi_fp4", "group_size": 32}
    return _write_sharded_model(tmp_path / "tiny_moe_fp4", fp4_tensors, _base_moe_config(qcfg))


@pytest.fixture
def tiny_dense_tied_dir(tmp_path: Path) -> Path:
    gen = torch.Generator().manual_seed(45)
    h, inter, kv_dim, vocab = 128, 256, 64, 256

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": randn(vocab, h),
    }
    for layer_idx in range(4):
        p = f"model.layers.{layer_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = randn(h, h)
        tensors[f"{p}.self_attn.k_proj.weight"] = randn(kv_dim, h)
        tensors[f"{p}.self_attn.v_proj.weight"] = randn(kv_dim, h)
        tensors[f"{p}.self_attn.o_proj.weight"] = randn(h, h)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.up_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.down_proj.weight"] = randn(h, inter)
    tensors["model.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)

    cfg = {
        "model_type": "tiny_dense",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": vocab,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    return _write_sharded_model(tmp_path / "tiny_dense_tied", tensors, cfg)
