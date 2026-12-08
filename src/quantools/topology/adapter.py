from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from safetensors import safe_open

from quantools.schema.types import LayerUnit, TensorRef

_LAYER_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")

_AUX_SUFFIXES = (
    ".weight_scale_inv",
    ".weight_scale",
    ".weight_global_scale",
    ".global_scale",
    ".weight_zero_point",
    ".weight_shape",
)


@dataclass
class ModelTopology:
    model_type: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    is_mla: bool
    tie_word_embeddings: bool
    units: list[LayerUnit] = field(default_factory=list)
    mtp_refs: dict[str, TensorRef] = field(default_factory=dict)
    num_attention_heads: int = 1
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None
    num_experts_per_tok: int = 2
    rope_theta: float | None = None
    rms_norm_eps: float = 1e-6


def _read_key_shard_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return dict(data["weight_map"])

    single_path = model_dir / "model.safetensors"
    if single_path.exists():
        with safe_open(single_path, framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}

    shard_files = sorted(model_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No safetensors index or shard found in {model_dir}")

    key_map: dict[str, str] = {}
    for shard in shard_files:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                key_map[k] = shard.name
    return key_map


def _detect_fp4_format(qcfg: dict) -> str:
    fmt = qcfg.get("format")
    if isinstance(fmt, str) and fmt and fmt not in ("pack-quantized", "compressed-tensors"):
        return fmt
    method = qcfg.get("quant_method")
    if method == "compressed-tensors":
        groups = qcfg.get("config_groups")
        if isinstance(groups, dict):
            for grp in groups.values():
                if not isinstance(grp, dict):
                    continue
                w_cfg = grp.get("weights") or {}
                fd = str(w_cfg.get("float_dtype") or "")
                if "nvfp4" in fd or w_cfg.get("group_size") == 16:
                    return "nvfp4"
                if "mxfp4" in fd:
                    return "mxfp4"
                if "fp4" in fd:
                    return "fp4"
        return "fp4"
    if isinstance(method, str) and method:
        return method
    return "fp4"


def _build_tensor_ref(key: str, shard_file: str, key_map: dict[str, str], config: dict) -> TensorRef:
    qcfg = config.get("quantization_config") or {}
    default_dtype = "fp16" if config.get("torch_dtype") == "float16" else "bf16"

    if key.endswith(".weight_packed"):
        stem = key[: -len(".weight_packed")]
        scale_key = f"{stem}.weight_scale" if f"{stem}.weight_scale" in key_map else None
        gscale_key = (
            f"{stem}.weight_global_scale"
            if f"{stem}.weight_global_scale" in key_map
            else (f"{stem}.global_scale" if f"{stem}.global_scale" in key_map else None)
        )
        shape_key = f"{stem}.weight_shape" if f"{stem}.weight_shape" in key_map else None
        return TensorRef(
            key=key,
            shard_file=shard_file,
            scale_key=scale_key,
            global_scale_key=gscale_key,
            shape_key=shape_key,
            source_format=_detect_fp4_format(qcfg),
        )

    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        scale_inv_key = f"{stem}.weight_scale_inv"
        scale_key = f"{stem}.weight_scale"
        gscale_key = (
            f"{stem}.weight_global_scale"
            if f"{stem}.weight_global_scale" in key_map
            else (f"{stem}.global_scale" if f"{stem}.global_scale" in key_map else None)
        )
        shape_key = f"{stem}.weight_shape" if f"{stem}.weight_shape" in key_map else None
        if scale_inv_key in key_map:
            return TensorRef(
                key=key,
                shard_file=shard_file,
                scale_key=scale_inv_key,
                global_scale_key=gscale_key,
                shape_key=shape_key,
                source_format="block_fp8",
            )
        if scale_key in key_map:
            fmt = _detect_fp4_format(qcfg) if qcfg.get("quant_method") == "fp4" or "fp4" in str(qcfg.get("format", "")) else str(qcfg.get("quant_method") or "scaled")
            return TensorRef(
                key=key,
                shard_file=shard_file,
                scale_key=scale_key,
                global_scale_key=gscale_key,
                shape_key=shape_key,
                source_format=fmt,
            )

    return TensorRef(key=key, shard_file=shard_file, source_format=default_dtype)


def parse_topology(model_dir: Path, passthrough_mtp: Literal["copy", "drop"] = "copy") -> ModelTopology:
    """Parse model config and safetensors key map into ordered LayerUnits without loading tensor payloads."""
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    key_map = _read_key_shard_map(model_dir)

    num_layers = int(config["num_hidden_layers"])
    hidden_size = int(config["hidden_size"])
    num_heads = int(config.get("num_attention_heads", 1))
    num_kv_heads = int(config.get("num_key_value_heads") or num_heads)
    kv_lora_rank = int(config["kv_lora_rank"]) if config.get("kv_lora_rank") is not None else None
    qk_nope_head_dim = int(config["qk_nope_head_dim"]) if config.get("qk_nope_head_dim") is not None else None
    qk_rope_head_dim = int(config["qk_rope_head_dim"]) if config.get("qk_rope_head_dim") is not None else None
    v_head_dim = int(config["v_head_dim"]) if config.get("v_head_dim") is not None else None
    num_experts_per_tok = int(config.get("num_experts_per_tok") or 2)
    raw_head_dim = config.get("head_dim")
    if raw_head_dim is not None:
        head_dim = int(raw_head_dim)
    elif v_head_dim is not None:
        head_dim = v_head_dim
    elif qk_nope_head_dim is not None and qk_rope_head_dim is not None:
        head_dim = qk_nope_head_dim + qk_rope_head_dim
    elif kv_lora_rank is not None:
        head_dim = kv_lora_rank
    else:
        head_dim = hidden_size // max(num_heads, 1)
    tie_word_embeddings = bool(config.get("tie_word_embeddings", False))
    rope_theta = float(config["rope_theta"]) if config.get("rope_theta") is not None else None
    rms_norm_eps = float(config.get("rms_norm_eps", 1e-6))
    model_type = str(config.get("model_type", "unknown"))

    primary_keys = [k for k in key_map if not k.endswith(_AUX_SUFFIXES)]
    is_mla = ("kv_lora_rank" in config) or any(
        "kv_a_proj_with_mqa" in k or "kv_a_layernorm" in k for k in primary_keys
    )

    embed_refs: dict[str, TensorRef] = {}
    decoder_units: dict[int, LayerUnit] = {
        i: LayerUnit(index=0, name=f"model.layers.{i}", kind="decoder")
        for i in range(num_layers)
    }
    final_norm_refs: dict[str, TensorRef] = {}
    lm_head_refs: dict[str, TensorRef] = {}
    mtp_refs: dict[str, TensorRef] = {}

    for key in primary_keys:
        ref = _build_tensor_ref(key, key_map[key], key_map, config)

        layer_match = _LAYER_RE.match(key)
        is_mtp = ".mtp." in key or key.startswith("mtp.")
        if layer_match:
            layer_idx = int(layer_match.group(1))
            if layer_idx >= num_layers or is_mtp:
                if passthrough_mtp == "copy":
                    mtp_refs[key] = ref
                continue

            unit = decoder_units[layer_idx]
            exp_match = _EXPERT_RE.search(key)
            if exp_match:
                exp_idx = int(exp_match.group(1))
                unit.moe_experts.setdefault(exp_idx, {})[key] = ref
            else:
                unit.tensor_refs[key] = ref
            continue

        if is_mtp:
            if passthrough_mtp == "copy":
                mtp_refs[key] = ref
            continue

        if "embed_tokens" in key or key.endswith("wte.weight"):
            embed_refs[key] = ref
        elif key.startswith("lm_head."):
            lm_head_refs[key] = ref
        elif key in ("model.norm.weight", "norm.weight") or key.endswith(".ln_f.weight"):
            final_norm_refs[key] = ref
        else:
            # Other top-level keys (e.g., rotary inv_freq) stay attached to final_norm or embed if needed.
            final_norm_refs[key] = ref

    units: list[LayerUnit] = []
    if embed_refs:
        units.append(LayerUnit(index=0, name="model.embed_tokens", kind="embed", tensor_refs=embed_refs))
    for i in range(num_layers):
        units.append(decoder_units[i])
    if final_norm_refs:
        units.append(LayerUnit(index=0, name="model.norm", kind="final_norm", tensor_refs=final_norm_refs))

    embed_weight_key = next((k for k in embed_refs if k.endswith(".weight")), "model.embed_tokens.weight")
    if lm_head_refs:
        units.append(LayerUnit(index=0, name="lm_head", kind="lm_head", tensor_refs=lm_head_refs, tied_to=None))
    elif tie_word_embeddings:
        units.append(
            LayerUnit(index=0, name="lm_head", kind="lm_head", tensor_refs={}, tied_to=embed_weight_key)
        )

    for idx, unit in enumerate(units):
        unit.index = idx

    return ModelTopology(
        model_type=model_type,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
        is_mla=is_mla,
        tie_word_embeddings=tie_word_embeddings,
        units=units,
        mtp_refs=mtp_refs,
        num_attention_heads=num_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        num_experts_per_tok=num_experts_per_tok,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
    )
