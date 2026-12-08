from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml

from quantools.backends.native_rtn import (
    compute_moe_router_indices,
    maybe_apply_unit_rotation,
    maybe_calibrate_kv_cache,
)
from quantools.backends.registry import DEFAULT_REGISTRY
from quantools.diagnostics.policy import (
    AnomalyDecision,
    apply_eval_feedback,
    build_recipe_comments,
    generate_adaptive_recipe,
)
from quantools.diagnostics.sensitivity import DiagnosticReport, _run_unit_forward, run_sensitivity_diagnosis
from quantools.distributed import ActivationCache, LayerStreamingEngine, init_dist_context, partition_layers
from quantools.distributed.engine import _recv_tensor_dict, _send_tensor_dict
from quantools.export import (
    ShardExporter,
    check_hotswap_compatibility,
    format_unit_tensors,
    validate_checkpoint,
)
from quantools.export.validator import ValidationReport
from quantools.io.decoder import DecoderRegistry
from quantools.io.loader import LazyShardLoader, StorageTransport
from quantools.schema.recipe import (
    KVCacheConfig,
    OverrideRule,
    QuantScheme,
    Recipe,
    ResolvedModuleConfig,
    resolve_unit_config,
    save_recipe,
    load_recipe,
)
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult, TensorRef
from quantools.telemetry import StageProfiler
from quantools.topology.adapter import ModelTopology, parse_topology
from quantools.transforms.rotation import apply_unit_rotation

_PLAIN_FLOAT_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_ROUND_FILE_RE = re.compile(r"^recipe_round(\d+)\.yaml$")

_SCHEME_PRESETS: dict[str, tuple[QuantScheme, KVCacheConfig | None]] = {
    "w4a8_kv8_head": (
        QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=4,
            w_type="int",
            w_symmetric=True,
            w_strategy="group",
            group_size=128,
            a_bits=8,
            a_type="int",
            a_symmetric=True,
            a_dynamic=True,
            a_strategy="token",
        ),
        KVCacheConfig(
            bits=8,
            type="float",
            float_dtype="fp8_e4m3",
            symmetric=True,
            dynamic=False,
            strategy="head",
            hook_point="post_rope",
            observer="minmax",
        ),
    ),
    "w4a16": (
        QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=4,
            w_type="int",
            w_symmetric=True,
            w_strategy="group",
            group_size=128,
            a_bits=None,
        ),
        None,
    ),
    "w8a8": (
        QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=8,
            w_type="int",
            w_symmetric=True,
            w_strategy="channel",
            group_size=None,
            a_bits=8,
            a_type="int",
            a_symmetric=True,
            a_dynamic=True,
            a_strategy="token",
        ),
        None,
    ),
    "fp8": (
        QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=8,
            w_type="float",
            w_float_dtype="fp8_e4m3",
            w_symmetric=True,
            w_strategy="channel",
            group_size=None,
            a_bits=None,
        ),
        None,
    ),
    "w4a4": (
        QuantScheme(
            backend="native_rtn",
            algorithm="rtn",
            w_bits=4,
            w_type="float",
            w_float_dtype="fp4_e2m1",
            w_symmetric=True,
            w_strategy="group",
            group_size=32,
            a_bits=4,
            a_type="float",
            a_symmetric=True,
            a_dynamic=True,
            a_strategy="token",
            extra={"a_float_dtype": "fp4_e2m1"},
        ),
        None,
    ),
}


def _preset_embed_ignore_rule() -> OverrideRule:
    return OverrideRule(
        pattern="*embed_tokens*",
        scheme=QuantScheme(ignore=True),
        reason="Keep embedding table unquantized",
    )


def resolve_base_scheme(spec: str) -> tuple[QuantScheme, KVCacheConfig | None, dict[str, Any]]:
    """Resolve a built-in scheme preset name or YAML scheme/recipe file path."""
    if spec in _SCHEME_PRESETS:
        scheme, kv_cfg = _SCHEME_PRESETS[spec]
        return (
            scheme.model_copy(deep=True),
            kv_cfg.model_copy(deep=True) if kv_cfg is not None else None,
            {"overrides": [_preset_embed_ignore_rule().model_dump(mode="json")]},
        )

    cfg_path = Path(spec)
    if not cfg_path.is_file():
        presets = ", ".join(sorted(_SCHEME_PRESETS))
        raise ValueError(
            f"Unknown --base-scheme preset {spec!r} and YAML file not found ({cfg_path}). "
            f"Supported presets: [{presets}]"
        )

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")

    extra_fields = dict(raw)
    base_spec = extra_fields.pop("base_scheme", None)
    base_scheme_obj: QuantScheme | None = None
    base_kv_obj: KVCacheConfig | None = None
    preset_overrides: list[dict[str, Any]] = []

    if isinstance(base_spec, str):
        base_scheme_obj, base_kv_obj, base_extra = resolve_base_scheme(base_spec)
        preset_overrides = list(base_extra.get("overrides", []))

    if "defaults" in extra_fields:
        defaults = QuantScheme.model_validate(extra_fields.pop("defaults"))
    elif base_scheme_obj is not None:
        defaults = base_scheme_obj
    elif any(k in extra_fields for k in ("w_bits", "backend", "algorithm", "w_type", "w_strategy")):
        defaults = QuantScheme.model_validate(extra_fields)
        extra_fields = {}
    else:
        defaults = QuantScheme()

    if "kv_cache" in extra_fields:
        raw_kv = extra_fields.pop("kv_cache")
        kv_cfg = KVCacheConfig.model_validate(raw_kv) if raw_kv is not None else None
    else:
        kv_cfg = base_kv_obj

    if preset_overrides:
        merged_overrides = list(preset_overrides)
        merged_overrides.extend(extra_fields.get("overrides") or [])
        extra_fields["overrides"] = merged_overrides

    return defaults, kv_cfg, extra_fields


def _read_vocab_size(model_dir: Path) -> int:
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab = cfg.get("vocab_size")
        if isinstance(vocab, int) and vocab > 0:
            return vocab
    return 256


def _load_optional_tokenizer(model_dir: Path) -> Any | None:
    tok_files = ("tokenizer.json", "tokenizer_config.json", "vocab.json")
    if any((model_dir / fname).is_file() for fname in tok_files):
        try:
            transformers = importlib.import_module("transformers")
            return transformers.AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        except Exception:
            return None
    return None


def _encode_texts_to_tokens(
    texts: list[str],
    model_dir: Path,
    vocab_size: int,
    seq_len: int,
    tokenizer: Any | None = None,
) -> torch.Tensor:
    if not texts:
        raise ValueError("Calibration text dataset produced 0 samples")
    tok = tokenizer if tokenizer is not None else _load_optional_tokenizer(model_dir)
    if tok is not None:
        try:
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max(seq_len, 64))
            return enc["input_ids"].to(torch.long).remainder(vocab_size)
        except Exception:
            pass

    rows: list[list[int]] = []
    for text in texts:
        words = text.strip().split()
        if not words:
            ids = [0]
        else:
            ids = [(zlib.crc32(w.encode("utf-8")) % max(1, vocab_size - 1)) + 1 for w in words[:seq_len]]
        if len(ids) < seq_len:
            ids = ids + [0] * (seq_len - len(ids))
        rows.append(ids[:seq_len])
    return torch.tensor(rows, dtype=torch.long)


def _records_to_tokens(records: list[Any], model_dir: Path, vocab_size: int, seq_len: int) -> torch.Tensor:
    from quantools.data.calibration import render_record

    id_rows: list[list[int]] = []
    texts: list[str] = []
    tok: Any | None = None
    tok_loaded = False
    for item in records:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            if "input_ids" in item and isinstance(item["input_ids"], list):
                seq = [int(x) % vocab_size for x in item["input_ids"][:seq_len]]
                if len(seq) < seq_len:
                    seq = seq + [0] * (seq_len - len(seq))
                id_rows.append(seq)
            elif any(k in item for k in ("messages", "conversations")):
                if not tok_loaded:
                    tok = _load_optional_tokenizer(model_dir)
                    tok_loaded = True
                rendered = render_record(item, tok)
                if rendered:
                    texts.append(rendered)
            else:
                for k in ("text", "prompt", "content", "instruction"):
                    if k in item and isinstance(item[k], str):
                        texts.append(item[k])
                        break
    if id_rows and not texts:
        return torch.tensor(id_rows, dtype=torch.long)
    if texts and not id_rows:
        return _encode_texts_to_tokens(texts, model_dir, vocab_size, seq_len, tokenizer=tok)
    if id_rows and texts:
        t_ids = _encode_texts_to_tokens(texts, model_dir, vocab_size, seq_len, tokenizer=tok)
        return torch.cat((torch.tensor(id_rows, dtype=torch.long), t_ids), dim=0)
    raise ValueError("Calibration records must contain 'input_ids', 'messages', or text fields ('text'/'prompt'/'content')")


def load_calibration_tokens(
    spec: str | None,
    model_dir: Path,
    max_samples: int = 128,
    seq_len: int = 16,
) -> torch.Tensor:
    """Load calibration token tensor from synthetic preset, local file, or optional HuggingFace datasets."""
    vocab_size = _read_vocab_size(model_dir)
    if spec is None or spec == "synthetic":
        n_rows = max(1, min(max_samples, 8))
        gen = torch.Generator().manual_seed(42)
        return torch.randint(0, vocab_size, (n_rows, seq_len), generator=gen, dtype=torch.long)

    path = Path(spec)
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix in (".pt", ".pth"):
            obj = torch.load(path, map_location="cpu", weights_only=True)
            tensor = obj["input_ids"] if isinstance(obj, dict) and "input_ids" in obj else obj
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Expected Tensor or {{'input_ids': Tensor}} in {path}, got {type(tensor).__name__}")
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            return tensor[:max_samples].to(torch.long).remainder(vocab_size)

        if suffix == ".jsonl":
            lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            return _records_to_tokens(lines[:max_samples], model_dir, vocab_size, seq_len)

        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else [raw]
            return _records_to_tokens(items[:max_samples], model_dir, vocab_size, seq_len)

        if suffix == ".parquet":
            try:
                pq = importlib.import_module("pyarrow.parquet")
                records = pq.read_table(path).to_pylist()[:max_samples]
            except ImportError:
                try:
                    pd = importlib.import_module("pandas")
                    records = pd.read_parquet(path).head(max_samples).to_dict(orient="records")
                except ImportError as exc:
                    raise ImportError(
                        f"Reading parquet calibration file {path} requires 'pyarrow' or 'pandas'."
                    ) from exc
            return _records_to_tokens(records, model_dir, vocab_size, seq_len)

        raise ValueError(f"Unsupported local calibration file extension {suffix!r}: {path}")

    try:
        datasets_mod = importlib.import_module("datasets")
    except ImportError as exc:
        raise ImportError(
            f"Calibration dataset {spec!r} requires the 'datasets' package "
            "(or pass --calib-data synthetic or a local .jsonl/.pt/.parquet file). "
            "Install with: pip install datasets"
        ) from exc

    ds = datasets_mod.load_dataset(spec, split=f"train[:{max_samples}]")
    return _records_to_tokens(list(ds), model_dir, vocab_size, seq_len)


def _weight_stem(key: str) -> str:
    for suffix in (".weight_packed", ".weight"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def _build_engine(
    model_dir: Path,
    recipe: Recipe,
    dist_ctx: DistContext,
    cache_root: Path,
) -> tuple[ModelTopology, LazyShardLoader | None, StorageTransport, ActivationCache, StageProfiler, LayerStreamingEngine]:
    topo = parse_topology(model_dir, passthrough_mtp=recipe.passthrough_mtp)
    need_loader = (recipe.storage == "shared_posix") or (dist_ctx.rank == 0) or (not dist_ctx.is_distributed)
    loader = LazyShardLoader(model_dir, topo, DecoderRegistry()) if need_loader else None
    transport = StorageTransport(mode=recipe.storage, dist_ctx=dist_ctx)
    rank_dir = cache_root / (f"rank{dist_ctx.rank}" if dist_ctx.is_distributed else "local")
    cache = ActivationCache(mode="disk", cache_dir=rank_dir, dtype=torch.bfloat16)
    profiler = StageProfiler()
    engine = LayerStreamingEngine(
        topology=topo,
        transport=transport,
        cache=cache,
        profiler=profiler,
        dist_ctx=dist_ctx,
        forward_mode=recipe.forward_mode,
    )
    return topo, loader, transport, cache, profiler, engine


def _build_unit_cfg_map(
    recipe: Recipe,
    unit: LayerUnit,
    weight_keys: list[str],
) -> dict[str, ResolvedModuleConfig]:
    primary_cfg = resolve_unit_config(recipe, unit.name, unit.name)
    cfg_map: dict[str, ResolvedModuleConfig] = {
        "default": primary_cfg,
        unit.name: primary_cfg,
    }
    all_keys = set(weight_keys) | set(unit.tensor_refs.keys())
    for exp_refs in unit.moe_experts.values():
        all_keys.update(exp_refs.keys())
    for key in sorted(all_keys):
        if key.endswith((".weight", ".weight_packed")):
            stem = _weight_stem(key)
            cfg_map[stem] = resolve_unit_config(recipe, unit.name, stem)
    return cfg_map


def _present_unit_refs(unit: LayerUnit, weights: dict[str, torch.Tensor]) -> list[TensorRef]:
    refs = list(unit.tensor_refs.values())
    for exp_refs in unit.moe_experts.values():
        if any(k in weights or f"{_weight_stem(k)}.weight" in weights for k in exp_refs):
            refs.extend(exp_refs.values())
    return refs


def _preserve_source_refs(unit: LayerUnit, recipe: Recipe) -> list[TensorRef]:
    all_refs = list(unit.tensor_refs.values())
    for exp_refs in unit.moe_experts.values():
        all_refs.extend(exp_refs.values())
    out: list[TensorRef] = []
    for ref in all_refs:
        cfg = resolve_unit_config(recipe, unit.name, _weight_stem(ref.key))
        if cfg.scheme.ignore and cfg.ignore_mode == "preserve_source":
            out.append(ref)
    return out


def _merge_unit_results(unit: LayerUnit, parts: list[QuantizedUnitResult]) -> QuantizedUnitResult:
    if len(parts) == 1:
        return parts[0]
    tensors: dict[str, torch.Tensor] = {}
    config_groups: list[dict[str, Any]] = []
    kv_scheme: dict[str, Any] | None = None
    online_transforms: list[dict[str, Any]] = []
    fused_records: list[dict[str, Any]] = []
    warnings: list[str] = []
    ignore_mode: str | None = None
    for part in parts:
        tensors.update(part.tensors)
        for idx, grp in enumerate(part.config_groups):
            g = dict(grp)
            g["group_name"] = f"{unit.name}:group_{len(config_groups) + idx}"
            config_groups.append(g)
        if kv_scheme is None and part.kv_scheme is not None:
            kv_scheme = part.kv_scheme
        online_transforms.extend(part.online_transforms)
        fused_records.extend(part.fused_records)
        for w in part.warnings:
            if w not in warnings:
                warnings.append(w)
        if ignore_mode is None and part.ignore_mode is not None:
            ignore_mode = part.ignore_mode
    return QuantizedUnitResult(
        unit_name=unit.name,
        tensors=tensors,
        config_groups=config_groups,
        kv_scheme=kv_scheme,
        online_transforms=online_transforms,
        fused_records=fused_records,
        warnings=warnings,
        ignore_mode=ignore_mode,
    )


def _validate_recipe_against_topology(
    recipe: Recipe,
    topo: ModelTopology,
    loader: LazyShardLoader | None,
    dist_ctx: DistContext,
) -> None:
    """Fail fast on invalid recipe/source combinations before streaming."""
    err_box: list[str | None] = [None]
    if not dist_ctx.is_distributed or dist_ctx.rank == 0:
        try:
            s0 = recipe.stage0_transform
            if s0 is not None:
                if s0.mode == "online_only":
                    raise ValueError(
                        "Stage-0 global R1 does not support mode='online_only'; "
                        "use mode='offline_only' or 'auto_fuse_or_online'."
                    )
                if s0.method == "spinquant":
                    raise ValueError(
                        "Stage-0 global R1 does not support method='spinquant'; "
                        "use method='hadamard' or 'quarot'."
                    )
                for unit in topo.units:
                    if unit.kind == "mtp":
                        continue
                    refs = list(unit.tensor_refs.values())
                    for exp_refs in unit.moe_experts.values():
                        refs.extend(exp_refs.values())
                    for ref in refs:
                        if ref.source_format in _PLAIN_FLOAT_FORMATS:
                            continue
                        cfg = resolve_unit_config(recipe, unit.name, _weight_stem(ref.key))
                        if cfg.scheme.ignore and cfg.ignore_mode == "preserve_source":
                            raise ValueError(
                                f"Stage-0 global R1 cannot combine with preserve_source on quantized input "
                                f"{ref.key!r} ({ref.source_format}); use ignore_mode: upcast_bf16"
                            )
                has_tied_lm_head = any(u.kind == "lm_head" and u.tied_to is not None for u in topo.units)
                if has_tied_lm_head and loader is not None:
                    fn_unit = next((u for u in topo.units if u.kind == "final_norm"), None)
                    if fn_unit is not None:
                        fn_w = loader.load_unit_tensors(fn_unit, decode=True)
                        for k, w in fn_w.items():
                            if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                                if not torch.allclose(
                                    w.to(torch.float32),
                                    torch.ones_like(w, dtype=torch.float32),
                                    atol=1e-5,
                                ):
                                    raise ValueError(
                                        "Stage-0 global R1 with non-unit final_norm weight cannot fold into tied "
                                        "lm_head without mutating embed_tokens; untie lm_head or omit stage0_transform."
                                    )
        except ValueError as exc:
            err_box[0] = str(exc)

    if dist_ctx.is_distributed and dist_ctx.world_size > 1:
        dist.broadcast_object_list(err_box, src=0)
    if err_box[0] is not None:
        raise ValueError(err_box[0])


def _run_backends_on_unit(
    unit: LayerUnit,
    work_weights: dict[str, torch.Tensor],
    calib_inputs: ActivationBatch | None,
    unit_cfg_map: dict[str, ResolvedModuleConfig],
    dist_ctx: DistContext,
    topo: ModelTopology,
) -> QuantizedUnitResult:
    primary_cfg = unit_cfg_map[unit.name]
    eff_calib = None if (unit.kind == "embed" and calib_inputs is not None and not calib_inputs.hidden_states.is_floating_point()) else calib_inputs
    topo_kwargs: dict[str, Any] = {
        "num_kv_heads": topo.num_kv_heads,
        "head_dim": topo.head_dim,
        "is_mla": topo.is_mla,
        "num_attention_heads": topo.num_attention_heads,
        "kv_lora_rank": topo.kv_lora_rank,
        "qk_nope_head_dim": topo.qk_nope_head_dim,
        "qk_rope_head_dim": topo.qk_rope_head_dim,
        "v_head_dim": topo.v_head_dim,
    }

    backends_by_key: dict[str, list[str]] = {}
    for key, t in work_weights.items():
        if key.endswith(".weight") and t.ndim == 2:
            bname = unit_cfg_map.get(_weight_stem(key), primary_cfg).scheme.backend
            backends_by_key.setdefault(bname, []).append(key)

    if len(backends_by_key) <= 1:
        bname = next(iter(backends_by_key), primary_cfg.scheme.backend)
        backend = DEFAULT_REGISTRY.get(bname)
        return backend.quantize_unit(
            unit,
            work_weights,
            eff_calib,
            unit_cfg_map,
            dist_ctx=dist_ctx,
            **topo_kwargs,
        )

    # Apply unit-level rotation & KV calibration once on the full unit before splitting by backend.
    rot_weights, unit_online, unit_fused = maybe_apply_unit_rotation(
        unit, work_weights, eff_calib, primary_cfg.transform, head_dim=topo.head_dim
    )
    kv_tensors, kv_scheme, kv_warnings = maybe_calibrate_kv_cache(
        unit,
        rot_weights,
        eff_calib,
        primary_cfg.kv_cache,
        num_kv_heads=topo.num_kv_heads,
        head_dim=topo.head_dim,
        is_mla=topo.is_mla,
        kv_lora_rank=topo.kv_lora_rank,
        qk_rope_head_dim=topo.qk_rope_head_dim,
    )

    backends_by_key = {}
    aux_keys: list[str] = []
    for key, t in rot_weights.items():
        if key.endswith(".weight") and t.ndim == 2:
            bname = unit_cfg_map.get(_weight_stem(key), primary_cfg).scheme.backend
            backends_by_key.setdefault(bname, []).append(key)
        else:
            aux_keys.append(key)

    parts: list[QuantizedUnitResult] = []
    primary_backend = primary_cfg.scheme.backend
    ordered_backends = ([primary_backend] if primary_backend in backends_by_key else []) + [
        b for b in backends_by_key if b != primary_backend
    ]
    no_rot_kv_cfg_map = {
        k: v.model_copy(update={"transform": None, "kv_cache": None})
        for k, v in unit_cfg_map.items()
    }
    for idx, bname in enumerate(ordered_backends):
        sub_weights = {k: rot_weights[k] for k in backends_by_key[bname]}
        if idx == 0:
            for k in aux_keys:
                sub_weights[k] = rot_weights[k]
        backend = DEFAULT_REGISTRY.get(bname)
        parts.append(
            backend.quantize_unit(
                unit,
                sub_weights,
                eff_calib,
                no_rot_kv_cfg_map,
                dist_ctx=dist_ctx,
                unit_weights=rot_weights,
                unit_online_transforms=unit_online,
                **topo_kwargs,
            )
        )
    merged = _merge_unit_results(unit, parts)
    merged.tensors.update(kv_tensors)
    if merged.kv_scheme is None and kv_scheme is not None:
        merged.kv_scheme = kv_scheme
    merged.online_transforms = list(unit_online) + list(merged.online_transforms)
    merged.fused_records = list(unit_fused) + list(merged.fused_records)
    for w in kv_warnings:
        if w not in merged.warnings:
            merged.warnings.append(w)
    return merged


def _strip_module_keys(tensors: dict[str, torch.Tensor], stem: str) -> None:
    for suffix in (
        ".weight",
        ".weight_scale",
        ".weight_scale_inv",
        ".weight_packed",
        ".weight_shape",
        ".weight_global_scale",
        ".global_scale",
        ".weight_zero_point",
        ".input_scale",
        ".input_zero_point",
    ):
        tensors.pop(f"{stem}{suffix}", None)


def _ensure_ignored_group(
    q_res: QuantizedUnitResult,
    unit_name: str,
    stem: str,
    cfg: ResolvedModuleConfig,
) -> None:
    for grp in q_res.config_groups:
        if stem in (grp.get("targets") or []):
            return
    q_res.config_groups.append(
        {
            "group_name": f"{unit_name}:ignore_{len(q_res.config_groups)}",
            "targets": [stem],
            "format": "dense",
            "weights": {"ignore": True},
            "ignore_mode": cfg.ignore_mode,
        }
    )


def _merge_formatted_unit_metas(unit_name: str, metas: list[dict[str, Any]]) -> dict[str, Any]:
    merged_groups: list[dict[str, Any]] = []
    seen_sigs: dict[str, int] = {}
    merged_ignore: list[str] = []
    merged_ignore_records: list[dict[str, Any]] = []
    seen_ignore_rec: set[tuple[str, str]] = set()
    kv_scheme: dict[str, Any] | None = None
    online_transforms: list[dict[str, Any]] = []
    seen_online: set[str] = set()
    fused_records: list[dict[str, Any]] = []
    seen_fused: set[str] = set()
    warnings: list[str] = []
    ignore_mode: str | None = None

    for meta in metas:
        raw_groups = meta.get("config_groups") or {}
        group_list = list(raw_groups.values()) if isinstance(raw_groups, dict) else list(raw_groups)
        for g in group_list:
            g_copy = copy.deepcopy(g)
            targets = list(g_copy.pop("targets", []))
            g_copy.pop("group_name", None)
            sig = json.dumps(g_copy, sort_keys=True)
            if sig not in seen_sigs:
                seen_sigs[sig] = len(merged_groups)
                merged_groups.append({**g_copy, "group_name": f"{unit_name}:group_{len(merged_groups)}", "targets": []})
            tgt_list = merged_groups[seen_sigs[sig]]["targets"]
            for t in targets:
                if t not in tgt_list:
                    tgt_list.append(t)

        for ign in meta.get("ignore", []):
            if ign not in merged_ignore:
                merged_ignore.append(ign)
        for rec in meta.get("ignore_records", []):
            key = (str(rec.get("target")), str(rec.get("ignore_mode")))
            if key not in seen_ignore_rec:
                seen_ignore_rec.add(key)
                merged_ignore_records.append(rec)
        if kv_scheme is None and meta.get("kv_scheme") is not None:
            kv_scheme = meta["kv_scheme"]
        for tr in meta.get("online_transforms", []):
            s = json.dumps(tr, sort_keys=True)
            if s not in seen_online:
                seen_online.add(s)
                online_transforms.append(tr)
        for fr in meta.get("fused_records", []):
            s = json.dumps(fr, sort_keys=True)
            if s not in seen_fused:
                seen_fused.add(s)
                fused_records.append(fr)
        for w in meta.get("warnings", []):
            if w not in warnings:
                warnings.append(w)
        if ignore_mode is None and meta.get("ignore_mode") is not None:
            ignore_mode = meta["ignore_mode"]

    return {
        "unit_name": unit_name,
        "config_groups": merged_groups,
        "ignore": merged_ignore,
        "ignore_records": merged_ignore_records,
        "kv_scheme": kv_scheme,
        "online_transforms": online_transforms,
        "fused_records": fused_records,
        "warnings": warnings,
        "ignore_mode": ignore_mode,
    }


def _gather_formatted_unit_to_rank0(
    dist_ctx: DistContext,
    local_tensors: dict[str, torch.Tensor],
    local_meta: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]] | None:
    if not dist_ctx.is_distributed or dist_ctx.world_size == 1:
        return local_tensors, local_meta

    rank = dist_ctx.rank
    world_size = dist_ctx.world_size
    device = dist_ctx.device
    specs = [(k, tuple(t.shape), t.dtype) for k, t in local_tensors.items()]
    payload = (specs, local_meta)
    gathered: list[Any] | None = [None] * world_size if rank == 0 else None
    dist.gather_object(payload, gathered, dst=0)

    if rank == 0:
        assert gathered is not None
        merged_tensors: dict[str, torch.Tensor] = dict(local_tensors)
        metas: list[dict[str, Any]] = [local_meta]
        for r in range(1, world_size):
            r_specs, r_meta = gathered[r]
            metas.append(r_meta)
            for k, shape, dtype in r_specs:
                nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
                if nbytes == 0:
                    t = torch.empty(shape, dtype=dtype, device=device)
                else:
                    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
                    dist.recv(buf, src=r)
                    t = buf.view(dtype).reshape(shape)
                if k not in merged_tensors:
                    merged_tensors[k] = t
        return merged_tensors, _merge_formatted_unit_metas(str(local_meta["unit_name"]), metas)

    for k, _, _ in specs:
        t = local_tensors[k]
        if t.numel() > 0:
            dist.send(t.to(device).contiguous().reshape(-1).view(torch.uint8), dst=0)
    return None


def _parse_layers_arg(layers_arg: str, topo: ModelTopology) -> set[str]:
    unit_names = {u.name for u in topo.units}
    selected: set[str] = set()
    for raw_tok in layers_arg.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok in unit_names:
            selected.add(tok)
        elif tok.isdigit() and f"model.layers.{tok}" in unit_names:
            selected.add(f"model.layers.{tok}")
        else:
            raise ValueError(
                f"Unknown unit {tok!r} in --layers; available units: {[u.name for u in topo.units]}"
            )
    if not selected:
        raise ValueError("--layers did not specify any valid unit names")
    return selected


def _resolve_tied_weight(
    unit: LayerUnit,
    topo: ModelTopology,
    loader: LazyShardLoader | None,
    tied_cache: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor | None:
    if not unit.tied_to:
        return None
    cached = tied_cache.get(unit.tied_to)
    if cached is not None:
        return cached.to(device)
    if loader is not None:
        embed_unit = next((u for u in topo.units if u.kind == "embed"), None)
        if embed_unit is not None:
            emb_w = loader.load_unit_tensors(embed_unit, decode=True, device=device)
            for k, v in emb_w.items():
                if k.endswith(".weight"):
                    tied_cache[k] = v.detach().cpu()
            if unit.tied_to in tied_cache:
                return tied_cache[unit.tied_to].to(device)
    return None


def _resolve_final_norm_weight(
    topo: ModelTopology,
    loader: LazyShardLoader | None,
    norm_cache: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor | None:
    if norm_cache:
        return next(iter(norm_cache.values())).to(device)
    if loader is not None:
        fn_unit = next((u for u in topo.units if u.kind == "final_norm"), None)
        if fn_unit is not None:
            fn_w = loader.load_unit_tensors(fn_unit, decode=True, device=device)
            for k, v in fn_w.items():
                if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                    norm_cache[k] = v.detach().cpu()
                    return v.to(device)
    return None


def _prescatter_rank0_lm_context(
    topo: ModelTopology,
    loader: LazyShardLoader | None,
    dist_ctx: DistContext,
    unit_names: list[str],
    tied_cache: dict[str, torch.Tensor],
    norm_cache: dict[str, torch.Tensor],
    *,
    need_norm: bool,
) -> None:
    if not dist_ctx.is_distributed or dist_ctx.world_size <= 1:
        return
    lm_unit = next((u for u in topo.units if u.kind == "lm_head"), None)
    if lm_unit is None or lm_unit.name not in unit_names:
        return
    owner_r = next(
        (r for r in range(dist_ctx.world_size) if lm_unit.name in partition_layers(unit_names, dist_ctx.world_size, r)),
        None,
    )
    if owner_r is None or owner_r == 0:
        return

    need_tied = lm_unit.tied_to is not None
    has_tied_lm_head = any(u.kind == "lm_head" and u.tied_to is not None for u in topo.units)
    need_fn = need_norm and not has_tied_lm_head
    if not need_tied and not need_fn:
        return

    if dist_ctx.rank == 0:
        payload: dict[str, torch.Tensor] = {}
        if need_tied and lm_unit.tied_to is not None:
            tw = _resolve_tied_weight(lm_unit, topo, loader, tied_cache, dist_ctx.device)
            if tw is not None:
                payload[f"__tied__::{lm_unit.tied_to}"] = tw
        if need_fn:
            fnw = _resolve_final_norm_weight(topo, loader, norm_cache, dist_ctx.device)
            if fnw is not None:
                payload["__norm__::final_norm"] = fnw
        _send_tensor_dict(payload, dst=owner_r, device=dist_ctx.device)
    elif dist_ctx.rank == owner_r:
        recvd = _recv_tensor_dict(src=0, device=dist_ctx.device)
        for k, v in recvd.items():
            if k.startswith("__tied__::"):
                tied_cache[k[len("__tied__::") :]] = v.detach().cpu()
            elif k.startswith("__norm__::"):
                norm_cache[k[len("__norm__::") :]] = v.detach().cpu()


def _topo_fwd_kwargs(topo: ModelTopology) -> dict[str, Any]:
    has_tied_lm_head = any(u.kind == "lm_head" and u.tied_to is not None for u in topo.units)
    return {
        "num_attention_heads": topo.num_attention_heads,
        "kv_lora_rank": topo.kv_lora_rank,
        "qk_nope_head_dim": topo.qk_nope_head_dim,
        "qk_rope_head_dim": topo.qk_rope_head_dim,
        "v_head_dim": topo.v_head_dim,
        "num_experts_per_tok": topo.num_experts_per_tok,
        "fold_final_norm": (not has_tied_lm_head),
        "rope_theta": topo.rope_theta,
        "rms_norm_eps": topo.rms_norm_eps,
    }


def _populate_missing_cache(
    engine: LayerStreamingEngine,
    loader: LazyShardLoader | None,
    recipe: Recipe,
    calib_tokens: torch.Tensor,
    target_units: set[str],
    tied_cache: dict[str, torch.Tensor],
    norm_cache: dict[str, torch.Tensor] | None = None,
) -> None:
    topo = engine.topology
    missing_indices = [i for i, u in enumerate(topo.units) if u.name in target_units and u.name not in engine.cache]
    if engine.dist_ctx.is_distributed and engine.dist_ctx.world_size > 1:
        all_missing: list[list[int] | None] = [None] * engine.dist_ctx.world_size
        dist.all_gather_object(all_missing, missing_indices)
        missing_indices = sorted({idx for part in all_missing if part for idx in part})
    if not missing_indices:
        return
    max_idx = max(missing_indices)
    prefix_names = {u.name for u in topo.units[: max_idx + 1]}
    eff_norm_cache = norm_cache if norm_cache is not None else {}
    fwd_kwargs = _topo_fwd_kwargs(topo)

    def _cache_fill_fn(
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        batch: ActivationBatch,
    ) -> tuple[ActivationBatch, None]:
        if unit.kind == "embed":
            for k, v in weights.items():
                if k.endswith(".weight"):
                    tied_cache[k] = v.detach().cpu()
        elif unit.kind == "final_norm":
            for k, v in weights.items():
                if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                    eff_norm_cache[k] = v.detach().cpu()
        tied_w = _resolve_tied_weight(unit, topo, loader, tied_cache, batch.hidden_states.device)
        fn_w = (
            _resolve_final_norm_weight(topo, loader, eff_norm_cache, batch.hidden_states.device)
            if (unit.kind == "lm_head" and recipe.stage0_transform is not None)
            else None
        )
        with torch.no_grad():
            out_b, _ = _run_unit_forward(
                unit,
                weights,
                batch,
                recipe,
                num_kv_heads=topo.num_kv_heads,
                head_dim=topo.head_dim,
                collect_metrics=False,
                run_quantized=False,
                dist_ctx=(engine.dist_ctx if engine.forward_mode == "layer_stream" else None),
                tied_embed_weight=tied_w,
                final_norm_weight=fn_w,
                **fwd_kwargs,
            )
        return out_b, None

    engine.run_streaming_pass(
        loader,
        calib_tokens,
        _cache_fill_fn,
        error_propagation=True,
        selected_units=prefix_names,
        prefetch=True,
    )


def _run_quantize_pipeline(
    recipe: Recipe,
    recipe_dir: Path,
    dist_ctx: DistContext,
    layers: list[str] | None = None,
    cascade_downstream: bool = False,
) -> tuple[Path, ValidationReport, StageProfiler]:
    model_dir = Path(recipe.model_path)
    output_dir = Path(recipe.output_dir)
    is_partial = layers is not None

    if is_partial:
        err_box: list[tuple[str, str] | None] = [None]
        if dist_ctx.rank == 0:
            try:
                check_hotswap_compatibility(output_dir / "quantools_manifest.json", recipe)
            except (ValueError, FileNotFoundError) as exc:
                err_box[0] = (type(exc).__name__, str(exc))
        if dist_ctx.is_distributed and dist_ctx.world_size > 1:
            dist.broadcast_object_list(err_box, src=0)
        if err_box[0] is not None:
            exc_name, exc_msg = err_box[0]
            if exc_name == "FileNotFoundError":
                raise FileNotFoundError(exc_msg)
            raise ValueError(exc_msg)

    cache_dir = recipe_dir / ".act_cache"
    topo, loader, transport, cache, profiler, engine = _build_engine(model_dir, recipe, dist_ctx, cache_dir)
    _validate_recipe_against_topology(recipe, topo, loader, dist_ctx)
    source_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    is_pp_dist = engine.forward_mode == "pp" and dist_ctx.is_distributed and dist_ctx.world_size > 1
    is_pp_shared_posix = is_pp_dist and transport.mode == "shared_posix"
    exporter = ShardExporter(output_dir, source_config) if (dist_ctx.rank == 0 or is_pp_shared_posix) else None

    selected_units: set[str] | None = None
    if layers is not None:
        selected_units = _parse_layers_arg(",".join(layers), topo)
        if cascade_downstream:
            min_idx = min(i for i, u in enumerate(topo.units) if u.name in selected_units)
            selected_units = {u.name for u in topo.units[min_idx:]}

    calib_tokens = load_calibration_tokens(recipe.calib_data, model_dir, max_samples=recipe.calib_samples)
    tied_cache: dict[str, torch.Tensor] = {}
    final_norm_cache: dict[str, torch.Tensor] = {}
    fwd_kwargs = _topo_fwd_kwargs(topo)

    if selected_units is not None:
        _populate_missing_cache(engine, loader, recipe, calib_tokens, selected_units, tied_cache, final_norm_cache)

    pp_raw_by_unit: dict[str, dict[str, torch.Tensor]] = {}
    pp_local_outputs: dict[str, dict[str, torch.Tensor]] = {}
    if is_pp_dist and transport.mode == "rank0_scatter_gather":
        all_names = [u.name for u in topo.units]
        _prescatter_rank0_lm_context(
            topo,
            loader,
            dist_ctx,
            all_names,
            tied_cache,
            final_norm_cache,
            need_norm=(recipe.stage0_transform is not None),
        )
        for other_r in range(1, dist_ctx.world_size):
            stage_names = set(partition_layers(all_names, dist_ctx.world_size, other_r))
            for u in topo.units:
                if u.name not in stage_names or (selected_units is not None and u.name not in selected_units):
                    continue
                ps_refs = _preserve_source_refs(u, recipe)
                if not ps_refs:
                    continue
                if dist_ctx.rank == 0:
                    assert loader is not None
                    with profiler.record(u.name, "io_decode"):
                        raw_u = loader.load_raw_tensors(ps_refs)
                    with profiler.record(u.name, "comm"):
                        _send_tensor_dict(raw_u, dst=other_r, device=dist_ctx.device)
                elif dist_ctx.rank == other_r:
                    with profiler.record(u.name, "comm"):
                        recvd = _recv_tensor_dict(src=0, device=dist_ctx.device)
                    pp_raw_by_unit[u.name] = {k: v.detach().cpu() for k, v in recvd.items()}

    def _quant_unit_fn(
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        batch: ActivationBatch,
    ) -> tuple[ActivationBatch, dict[str, Any] | None]:
        if unit.kind == "embed":
            for k, v in weights.items():
                if k.endswith(".weight"):
                    tied_cache[k] = v.detach().cpu()
        elif unit.kind == "final_norm":
            for k, v in weights.items():
                if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                    final_norm_cache[k] = v.detach().cpu()

        tied_w = _resolve_tied_weight(unit, topo, loader, tied_cache, batch.hidden_states.device)
        fn_w = (
            _resolve_final_norm_weight(topo, loader, final_norm_cache, batch.hidden_states.device)
            if (unit.kind == "lm_head" and recipe.stage0_transform is not None)
            else None
        )
        # Skip full lm_head forward logits allocation when lm_head is the terminal unit in quantize.
        if unit.kind == "lm_head" and unit.name == topo.units[-1].name:
            out_batch = batch
        else:
            with torch.no_grad():
                out_batch, _ = _run_unit_forward(
                    unit,
                    weights,
                    batch,
                    recipe,
                    num_kv_heads=topo.num_kv_heads,
                    head_dim=topo.head_dim,
                    collect_metrics=False,
                    run_quantized=True,
                    dist_ctx=(dist_ctx if engine.forward_mode == "layer_stream" else None),
                    tied_embed_weight=tied_w,
                    final_norm_weight=fn_w,
                    **fwd_kwargs,
                )

        work_weights = dict(weights)
        s0_online: list[dict[str, Any]] = []
        s0_fused: list[dict[str, Any]] = []
        if recipe.stage0_transform is not None:
            s0_calib = batch.hidden_states if batch.hidden_states.is_floating_point() else None
            if unit.kind == "lm_head" and unit.tied_to is not None:
                s0_in = {unit.tied_to: tied_w} if tied_w is not None else {}
                s0_res = apply_unit_rotation(
                    unit,
                    s0_in,
                    s0_calib,
                    recipe.stage0_transform,
                    head_dim=topo.head_dim,
                    final_norm_weight=fn_w,
                )
                s0_online = s0_res.online_transforms
                s0_fused = s0_res.fused_records
            else:
                s0_res = apply_unit_rotation(
                    unit,
                    work_weights,
                    s0_calib,
                    recipe.stage0_transform,
                    head_dim=topo.head_dim,
                    final_norm_weight=fn_w,
                    fold_final_norm=(not any(u.kind == "lm_head" and u.tied_to is not None for u in topo.units)),
                )
                work_weights = s0_res.weights
                s0_online = s0_res.online_transforms
                s0_fused = s0_res.fused_records

        unit_cfg_map = _build_unit_cfg_map(recipe, unit, list(work_weights.keys()))
        primary_cfg = unit_cfg_map[unit.name]

        # Fetch raw (un-decoded) tensors only for preserve_source ignored modules; upcast_bf16 keeps accurate LazyShardLoader decode.
        raw_weights: dict[str, torch.Tensor] | None = None
        ps_refs = _preserve_source_refs(unit, recipe)
        if ps_refs:
            if is_pp_dist:
                if transport.mode == "rank0_scatter_gather" and dist_ctx.rank != 0:
                    raw_weights = pp_raw_by_unit.pop(unit.name, None)
                elif loader is not None:
                    with profiler.record(unit.name, "io_decode"):
                        raw_weights = loader.load_raw_tensors(ps_refs)
            else:
                assigned = engine._assigned_experts_for(unit, split_experts=True)
                with profiler.record(unit.name, "io_decode"):
                    raw_weights = transport.fetch_unit_weights(loader, unit, assigned, decode=False)

        backend_batch = batch
        if (
            unit.kind == "decoder"
            and unit.moe_experts
            and batch.router_indices is None
            and batch.hidden_states.is_floating_point()
            and batch.hidden_states.numel() > 0
        ):
            r_indices = compute_moe_router_indices(
                work_weights,
                batch.hidden_states,
                expert_ids=sorted(unit.moe_experts.keys()),
                top_k=topo.num_experts_per_tok,
                num_kv_heads=topo.num_kv_heads,
                head_dim=topo.head_dim,
                is_mla=topo.is_mla,
                num_attention_heads=topo.num_attention_heads,
                kv_lora_rank=topo.kv_lora_rank,
                qk_nope_head_dim=topo.qk_nope_head_dim,
                qk_rope_head_dim=topo.qk_rope_head_dim,
                v_head_dim=topo.v_head_dim,
            )
            if r_indices is not None:
                backend_batch = ActivationBatch(
                    hidden_states=batch.hidden_states,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    router_indices=r_indices,
                )

        if unit.kind == "lm_head" and unit.tied_to is not None and not work_weights:
            rot_online = list(s0_online)
            rot_fused = list(s0_fused)
            extra_tensors: dict[str, torch.Tensor] = {}
            if primary_cfg.transform is not None:
                rot_in: dict[str, torch.Tensor] = {}
                if tied_w is not None:
                    eff_tied = tied_w
                    if recipe.stage0_transform is not None:
                        emb_dummy = LayerUnit(index=0, name="model.embed_tokens", kind="embed")
                        eff_tied = apply_unit_rotation(
                            emb_dummy,
                            {unit.tied_to: tied_w},
                            None,
                            recipe.stage0_transform,
                            head_dim=topo.head_dim,
                        ).weights[unit.tied_to]
                    rot_in[unit.tied_to] = eff_tied
                calib_t = batch.hidden_states if batch.hidden_states.is_floating_point() else None
                loc_res = apply_unit_rotation(
                    unit, rot_in, calib_t, primary_cfg.transform, head_dim=topo.head_dim
                )
                extra_tensors = {k: v for k, v in loc_res.weights.items() if k != unit.tied_to}
                rot_online.extend(loc_res.online_transforms)
                rot_fused.extend(loc_res.fused_records)
            q_res = QuantizedUnitResult(
                unit_name=unit.name,
                tensors=extra_tensors,
                config_groups=[],
                online_transforms=rot_online,
                fused_records=rot_fused,
            )
        else:
            q_res = _run_backends_on_unit(unit, work_weights, backend_batch, unit_cfg_map, dist_ctx, topo)
            if s0_online or s0_fused:
                q_res.online_transforms = list(s0_online) + list(q_res.online_transforms)
                q_res.fused_records = list(s0_fused) + list(q_res.fused_records)

        if raw_weights is not None:
            for ref in _present_unit_refs(unit, weights):
                stem = _weight_stem(ref.key)
                mcfg = unit_cfg_map.get(stem)
                if mcfg is None or not mcfg.scheme.ignore or mcfg.ignore_mode != "preserve_source":
                    continue
                has_rot = (recipe.stage0_transform is not None) or (mcfg.transform is not None)
                if ref.source_format in _PLAIN_FLOAT_FORMATS and has_rot:
                    continue
                _strip_module_keys(q_res.tensors, stem)
                seen_raw: set[str] = set()
                for raw_key in (ref.key, ref.scale_key, ref.global_scale_key, ref.shape_key, f"{stem}.weight_shape"):
                    if raw_key is not None and raw_key not in seen_raw and raw_key in raw_weights:
                        seen_raw.add(raw_key)
                        q_res.tensors[raw_key] = raw_weights[raw_key]
                _ensure_ignored_group(q_res, unit.name, stem, mcfg)
                if q_res.ignore_mode is None:
                    q_res.ignore_mode = mcfg.ignore_mode

        with profiler.record(unit.name, "export"):
            formatted_tensors, formatted_meta = format_unit_tensors(q_res)
            if is_pp_shared_posix:
                assert exporter is not None
                exporter.write_unit_shard(unit.name, formatted_tensors, formatted_meta)
                return out_batch, None
            if is_pp_dist:
                if dist_ctx.rank == 0 and exporter is not None:
                    exporter.write_unit_shard(unit.name, formatted_tensors, formatted_meta)
                else:
                    pp_local_outputs[unit.name] = {
                        k: v.detach().cpu().contiguous() for k, v in formatted_tensors.items()
                    }
                return out_batch, formatted_meta
            if dist_ctx.is_distributed and dist_ctx.world_size > 1:
                gathered = _gather_formatted_unit_to_rank0(dist_ctx, formatted_tensors, formatted_meta)
                if gathered is not None and exporter is not None:
                    merged_t, merged_m = gathered
                    exporter.write_unit_shard(unit.name, merged_t, merged_m)
            elif exporter is not None:
                exporter.write_unit_shard(unit.name, formatted_tensors, formatted_meta)

        return out_batch, None

    eff_error_prop = cascade_downstream if is_partial else recipe.error_propagation
    pp_results = engine.run_streaming_pass(
        loader,
        calib_tokens,
        _quant_unit_fn,
        error_propagation=eff_error_prop,
        selected_units=selected_units,
        prefetch=True,
    )

    if is_pp_shared_posix:
        dist.barrier()
    elif is_pp_dist:
        all_names = [u.name for u in topo.units]
        for other_r in range(1, dist_ctx.world_size):
            stage_names = set(partition_layers(all_names, dist_ctx.world_size, other_r))
            for unit in topo.units:
                if unit.name not in stage_names or (selected_units is not None and unit.name not in selected_units):
                    continue
                if dist_ctx.rank == other_r:
                    local_t = pp_local_outputs.pop(unit.name, {})
                    with profiler.record(unit.name, "comm"):
                        _send_tensor_dict(local_t, dst=0, device=dist_ctx.device)
                elif dist_ctx.rank == 0 and exporter is not None:
                    with profiler.record(unit.name, "comm"):
                        u_tensors = _recv_tensor_dict(src=other_r, device=dist_ctx.device)
                    u_meta = pp_results.get(unit.name) or {}
                    with profiler.record(unit.name, "export"):
                        exporter.write_unit_shard(unit.name, u_tensors, u_meta)

    report_box: list[ValidationReport | None] = [None]
    if dist_ctx.rank == 0 and exporter is not None:
        pt_tensors: dict[str, torch.Tensor] | None = None
        if recipe.passthrough_mtp == "drop":
            (exporter.shards_dir / "passthrough.safetensors").unlink(missing_ok=True)
            (exporter.shards_dir / "passthrough.meta.json").unlink(missing_ok=True)
        elif recipe.passthrough_mtp == "copy" and topo.mtp_refs and loader is not None:
            pt_meta_exists = (exporter.shards_dir / "passthrough.meta.json").is_file()
            if not (is_partial and pt_meta_exists):
                pt_tensors = loader.load_raw_tensors(list(topo.mtp_refs.values()))

        exporter.finalize(recipe, topo, passthrough_tensors=pt_tensors)
        profiler.save_json(output_dir / "profiler.json")
        if recipe_dir != output_dir and not is_partial:
            profiler.save_json(recipe_dir / "profiler.json")
        report_box[0] = validate_checkpoint(output_dir)

    if dist_ctx.is_distributed and dist_ctx.world_size > 1:
        dist.broadcast_object_list(report_box, src=0)
        dist.barrier()

    assert report_box[0] is not None
    return output_dir, report_box[0], profiler


def _print_validation(report: ValidationReport, ckpt_dir: Path) -> None:
    status = "PASS" if report.ok else "FAIL"
    print(f"[quantools validate] {status}: {ckpt_dir}")
    for warn in report.warnings:
        print(f"  WARN: {warn}", file=sys.stderr)
    for err in report.errors:
        print(f"  ERROR: {err}", file=sys.stderr)


def _load_latest_recipe_in_run_dir(run_dir: Path) -> tuple[Recipe, int]:
    latest_round = 0
    latest_path = run_dir / "recipe.yaml"
    for p in run_dir.glob("recipe_round*.yaml"):
        m = _ROUND_FILE_RE.match(p.name)
        if m:
            r = int(m.group(1))
            if r > latest_round:
                latest_round = r
                latest_path = p
    if not latest_path.is_file():
        raise FileNotFoundError(f"Missing recipe.yaml in run directory: {run_dir}")
    return load_recipe(latest_path), latest_round


def _compute_after_report(
    run_dir: Path,
    updated_recipe: Recipe,
    before_report: DiagnosticReport,
    changed_units: list[str],
    dist_ctx: DistContext,
) -> DiagnosticReport:
    model_dir = Path(updated_recipe.model_path)
    topo, loader, transport, cache, _, engine = _build_engine(
        model_dir, updated_recipe, dist_ctx, run_dir / ".act_cache"
    )
    del cache
    _validate_recipe_against_topology(updated_recipe, topo, loader, dist_ctx)
    calib_tokens = load_calibration_tokens(
        updated_recipe.calib_data, model_dir, max_samples=updated_recipe.calib_samples
    )
    if topo.num_layers <= 8:
        return run_sensitivity_diagnosis(
            engine, loader, updated_recipe, calib_tokens, top_k_e2e=min(4, len(topo.units))
        )

    # For large models, only re-probe hot-swapped units from cached inputs.
    units_by_name = {u.name: u for u in topo.units}
    lp_units = [u for u in changed_units if u in units_by_name]
    target_set = set(lp_units)
    tied_cache: dict[str, torch.Tensor] = {}
    norm_cache: dict[str, torch.Tensor] = {}
    _populate_missing_cache(engine, loader, updated_recipe, calib_tokens, target_set, tied_cache, norm_cache)
    if transport.mode == "rank0_scatter_gather":
        _prescatter_rank0_lm_context(
            topo,
            loader,
            dist_ctx,
            lp_units,
            tied_cache,
            norm_cache,
            need_norm=(updated_recipe.stage0_transform is not None),
        )
    fwd_kwargs = _topo_fwd_kwargs(topo)

    def _probe_fn(unit: LayerUnit, weights: dict[str, torch.Tensor], batch: ActivationBatch) -> Any:
        tied_w = _resolve_tied_weight(unit, topo, loader, tied_cache, batch.hidden_states.device)
        fn_w = (
            _resolve_final_norm_weight(topo, loader, norm_cache, batch.hidden_states.device)
            if (unit.kind == "lm_head" and updated_recipe.stage0_transform is not None)
            else None
        )
        with torch.no_grad():
            _, metrics = _run_unit_forward(
                unit,
                weights,
                batch,
                updated_recipe,
                num_kv_heads=topo.num_kv_heads,
                head_dim=topo.head_dim,
                collect_metrics=True,
                run_quantized=False,
                dist_ctx=None,
                tied_embed_weight=tied_w,
                final_norm_weight=fn_w,
                **fwd_kwargs,
            )
        return metrics

    probed = engine.run_layer_parallel(loader, lp_units, _probe_fn)
    updated_metrics = [probed.get(m.unit_name, m) for m in before_report.unit_metrics]
    return DiagnosticReport(
        unit_metrics=updated_metrics,
        component_matrix=before_report.component_matrix,
        topk_e2e=before_report.topk_e2e,
        metadata=before_report.metadata,
    )


def _save_decisions(run_dir: Path, decisions: list[AnomalyDecision]) -> None:
    payload = [
        {
            "unit_name": d.unit_name,
            "reason": d.reason,
            "anomaly_type": d.anomaly_type,
            "action_summary": d.action_summary,
            "override": d.override.model_dump(mode="json", exclude_unset=True),
        }
        for d in decisions
    ]
    (run_dir / "decisions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_decisions(run_dir: Path, recipe: Recipe) -> list[AnomalyDecision]:
    dec_path = run_dir / "decisions.json"
    if dec_path.is_file():
        raw = json.loads(dec_path.read_text(encoding="utf-8"))
        return [
            AnomalyDecision(
                unit_name=str(item["unit_name"]),
                reason=str(item["reason"]),
                anomaly_type=item["anomaly_type"],
                action_summary=str(item["action_summary"]),
                override=OverrideRule.model_validate(item["override"]),
            )
            for item in raw
        ]
    # Reconstruct fallback decisions from persisted recipe overrides if decisions.json is absent.
    rebuilt: list[AnomalyDecision] = []
    for rule in recipe.overrides:
        if not rule.reason:
            continue
        atype = "eval_drop_fallback" if "Round " in rule.reason else (
            "high_mu_ratio" if rule.transform is not None else "high_weight_err"
        )
        action = rule.reason.split("->", 1)[-1].strip() if "->" in rule.reason else rule.reason
        rebuilt.append(
            AnomalyDecision(
                unit_name=rule.pattern,
                reason=rule.reason,
                anomaly_type=atype,  # type: ignore[arg-type]
                action_summary=action,
                override=rule,
            )
        )
    return rebuilt


def _merge_decisions(
    prev: list[AnomalyDecision],
    incoming: list[AnomalyDecision],
) -> list[AnomalyDecision]:
    by_unit: dict[str, AnomalyDecision] = {d.unit_name: d for d in prev}
    for d in incoming:
        by_unit[d.unit_name] = d
    return list(by_unit.values())


def _run_diagnose_pipeline(
    model_dir: Path,
    base_recipe: Recipe,
    out_dir: Path,
    dist_ctx: DistContext,
    top_k_e2e: int = 8,
) -> tuple[Recipe, DiagnosticReport, list[AnomalyDecision]]:
    topo, loader, _, _, profiler, engine = _build_engine(
        model_dir, base_recipe, dist_ctx, out_dir / ".act_cache"
    )
    _validate_recipe_against_topology(base_recipe, topo, loader, dist_ctx)
    del topo
    calib_tokens = load_calibration_tokens(
        base_recipe.calib_data, model_dir, max_samples=base_recipe.calib_samples
    )
    report = run_sensitivity_diagnosis(engine, loader, base_recipe, calib_tokens, top_k_e2e=top_k_e2e)
    adaptive_recipe, decisions = generate_adaptive_recipe(base_recipe, report)

    if dist_ctx.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "after_metrics.json").unlink(missing_ok=True)
        report.save_json(out_dir / "metrics.json")
        profiler.save_json(out_dir / "profiler.json")
        _save_decisions(out_dir, decisions)
        comments = build_recipe_comments(decisions)
        save_recipe(adaptive_recipe, out_dir / "recipe.yaml", comments=comments)
        from quantools.diagnostics.visualizer import render_diagnostic_charts

        render_diagnostic_charts(report, decisions, out_dir, profiler_summary=profiler.summary())

    if dist_ctx.is_distributed and dist_ctx.world_size > 1:
        dist.barrier()
    return adaptive_recipe, report, decisions


def _cmd_diagnose(args: argparse.Namespace, dist_ctx: DistContext) -> int:
    model_dir = Path(args.model)
    out_dir = Path(args.out)
    defaults, kv_cfg, extra = resolve_base_scheme(args.base_scheme)

    recipe_payload: dict[str, Any] = {
        **extra,
        "model_path": str(model_dir),
        "output_dir": str(extra.get("output_dir") or (out_dir / "output")),
        "defaults": defaults.model_dump(mode="json"),
        "kv_cache": kv_cfg.model_dump(mode="json") if kv_cfg is not None else None,
        "calib_data": args.calib_data,
        "calib_samples": args.calib_samples,
    }
    if args.storage is not None:
        recipe_payload["storage"] = args.storage
    if args.forward_mode is not None:
        recipe_payload["forward_mode"] = args.forward_mode
    if args.passthrough_mtp is not None:
        recipe_payload["passthrough_mtp"] = args.passthrough_mtp
    if args.ignore_mode is not None:
        recipe_payload["ignore_mode"] = args.ignore_mode

    base_recipe = Recipe.model_validate(recipe_payload)
    _, _, decisions = _run_diagnose_pipeline(
        model_dir, base_recipe, out_dir, dist_ctx, top_k_e2e=args.top_k_e2e
    )
    if dist_ctx.rank == 0:
        print(
            f"[quantools diagnose] Saved recipe -> {out_dir / 'recipe.yaml'}, "
            f"report -> {out_dir / 'report.html'} ({len(decisions)} anomalies flagged)"
        )
    return 0


def _cmd_quantize(args: argparse.Namespace, dist_ctx: DistContext) -> int:
    recipe_path = Path(args.recipe)
    recipe = load_recipe(recipe_path)
    layers = [s.strip() for s in args.layers.split(",") if s.strip()] if args.layers else None
    output_dir, report, _ = _run_quantize_pipeline(
        recipe,
        recipe_path.parent,
        dist_ctx,
        layers=layers,
        cascade_downstream=bool(args.cascade_downstream),
    )
    if dist_ctx.rank == 0:
        _print_validation(report, output_dir)
        if report.ok:
            print(f"[quantools quantize] Checkpoint ready at: {output_dir}")
    return 0 if report.ok else 1


def _run_feedback_step(
    run_dir: Path,
    eval_results: dict[str, Any],
    auto_patch: bool,
    dist_ctx: DistContext,
    eval_comparison: dict[str, Any] | None = None,
) -> tuple[bool, list[str], int]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Missing metrics.json in run directory: {run_dir}")

    report = DiagnosticReport.load_json(metrics_path)
    current_recipe, latest_round = _load_latest_recipe_in_run_dir(run_dir)
    next_round = latest_round + 1

    prev_decisions = _load_decisions(run_dir, current_recipe)
    after_metrics_path = run_dir / "after_metrics.json"
    prev_after_report = (
        DiagnosticReport.load_json(after_metrics_path) if after_metrics_path.is_file() else None
    )

    updated_recipe, changed_units, decisions = apply_eval_feedback(
        current_recipe, report, eval_results, round_idx=next_round
    )
    merged_decisions = _merge_decisions(prev_decisions, decisions) if decisions else prev_decisions

    round_recipe_path = run_dir / f"recipe_round{next_round}.yaml"
    if dist_ctx.rank == 0 and changed_units:
        save_recipe(updated_recipe, round_recipe_path, comments=build_recipe_comments(decisions))
        _save_decisions(run_dir, merged_decisions)

    if dist_ctx.is_distributed and dist_ctx.world_size > 1:
        dist.barrier()

    after_report: DiagnosticReport | None = prev_after_report
    validation_ok = True
    if auto_patch and changed_units:
        output_dir, val_report, _ = _run_quantize_pipeline(
            updated_recipe,
            run_dir,
            dist_ctx,
            layers=changed_units,
            cascade_downstream=False,
        )
        validation_ok = val_report.ok
        if dist_ctx.rank == 0:
            _print_validation(val_report, output_dir)
        after_report = _compute_after_report(
            run_dir, updated_recipe, prev_after_report or report, changed_units, dist_ctx
        )
        if dist_ctx.rank == 0 and after_report is not None:
            after_report.save_json(after_metrics_path)

    if dist_ctx.rank == 0:
        prof_path = run_dir / "profiler.json"
        prof_summary = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.is_file() else None
        from quantools.diagnostics.visualizer import render_diagnostic_charts

        render_diagnostic_charts(
            report,
            merged_decisions,
            run_dir,
            profiler_summary=prof_summary,
            before_after_report=after_report,
            eval_comparison=eval_comparison or eval_results,
        )

    return validation_ok, changed_units, next_round


def _cmd_feedback(args: argparse.Namespace, dist_ctx: DistContext) -> int:
    run_dir = Path(args.run_dir)
    eval_path = Path(args.eval_results)
    if not eval_path.is_file():
        raise FileNotFoundError(f"Eval results JSON not found: {eval_path}")
    eval_results = json.loads(eval_path.read_text(encoding="utf-8"))
    validation_ok, changed_units, next_round = _run_feedback_step(
        run_dir, eval_results, bool(args.auto_patch), dist_ctx
    )
    if dist_ctx.rank == 0:
        if changed_units:
            print(
                f"[quantools feedback] Round {next_round}: patched {changed_units} -> "
                f"{run_dir / f'recipe_round{next_round}.yaml'}"
            )
        else:
            print("[quantools feedback] Eval gate passed; no hot-swap patches needed.")
    return 0 if validation_ok else 1


def _execute_eval_cmd(
    eval_cmd: str,
    output_dir: Path,
    run_dir: Path,
    eval_out: Path,
    round_idx: int,
) -> dict[str, Any]:
    cmd = (
        eval_cmd.replace("{output_dir}", str(output_dir))
        .replace("{checkpoint}", str(output_dir))
        .replace("{ckpt_dir}", str(output_dir))
        .replace("{run_dir}", str(run_dir))
        .replace("{eval_out}", str(eval_out))
        .replace("{round}", str(round_idx))
    )
    env = {
        **os.environ,
        "QUANTOOLS_OUTPUT_DIR": str(output_dir),
        "QUANTOOLS_RUN_DIR": str(run_dir),
        "QUANTOOLS_EVAL_OUT": str(eval_out),
        "QUANTOOLS_ROUND": str(round_idx),
    }
    proc = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"--eval-cmd failed (exit {proc.returncode}): {cmd}\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    if eval_out.is_file():
        return json.loads(eval_out.read_text(encoding="utf-8"))
    stdout_stripped = proc.stdout.strip()
    if stdout_stripped:
        try:
            parsed = json.loads(stdout_stripped)
            if isinstance(parsed, dict):
                eval_out.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                return parsed
        except json.JSONDecodeError:
            pass
    raise FileNotFoundError(
        f"--eval-cmd finished without creating {eval_out} or printing JSON to stdout"
    )


def _cmd_run(args: argparse.Namespace, dist_ctx: DistContext) -> int:
    model_dir = Path(args.model)
    cfg_path = Path(args.config)
    defaults, kv_cfg, raw_cfg = resolve_base_scheme(str(cfg_path))
    top_k_e2e = int(raw_cfg.pop("top_k_e2e", args.top_k_e2e))

    cfg_run_dir = raw_cfg.pop("run_dir", None)
    cfg_out_dir = raw_cfg.get("output_dir")
    if args.out is not None:
        run_dir = Path(args.out)
    elif cfg_run_dir is not None:
        run_dir = Path(cfg_run_dir)
    elif cfg_out_dir is not None:
        out_p = Path(cfg_out_dir)
        run_dir = out_p.parent if out_p.name == "output" else out_p.with_name(f"{out_p.name}_run")
    else:
        run_dir = Path("runs") / f"{model_dir.name}_auto"

    output_dir = Path(cfg_out_dir) if cfg_out_dir is not None else (run_dir / "output")
    recipe_payload: dict[str, Any] = {
        **raw_cfg,
        "model_path": str(model_dir),
        "output_dir": str(output_dir),
        "defaults": defaults.model_dump(mode="json"),
        "kv_cache": kv_cfg.model_dump(mode="json") if kv_cfg is not None else None,
    }
    if args.storage is not None:
        recipe_payload["storage"] = args.storage
    if args.calib_data is not None:
        recipe_payload["calib_data"] = args.calib_data

    base_recipe = Recipe.model_validate(recipe_payload)
    adaptive_recipe, _, _ = _run_diagnose_pipeline(
        model_dir, base_recipe, run_dir, dist_ctx, top_k_e2e=top_k_e2e
    )

    output_dir, val_report, _ = _run_quantize_pipeline(adaptive_recipe, run_dir, dist_ctx)
    if dist_ctx.rank == 0:
        _print_validation(val_report, output_dir)
    if not val_report.ok:
        return 1

    if not args.eval_cmd:
        if dist_ctx.rank == 0:
            print(f"[quantools run] Checkpoint ready for inference engine: {output_dir}")
        return 0

    max_rounds = max(0, int(adaptive_recipe.eval_gate.max_fallback_rounds))
    initial_eval: dict[str, Any] | None = None

    for round_idx in range(max_rounds + 1):
        eval_box: list[dict[str, Any] | None] = [None]
        if dist_ctx.rank == 0:
            eval_out = Path(args.eval_out) if args.eval_out else (run_dir / f"eval_results_round{round_idx}.json")
            eval_box[0] = _execute_eval_cmd(args.eval_cmd, output_dir, run_dir, eval_out, round_idx)
        if dist_ctx.is_distributed and dist_ctx.world_size > 1:
            dist.broadcast_object_list(eval_box, src=0)
        eval_results = eval_box[0]
        assert eval_results is not None

        if initial_eval is None:
            initial_eval = eval_results
            eval_comparison = eval_results
        else:
            eval_comparison = {
                "baseline": initial_eval.get("baseline", {}),
                "quantized": initial_eval.get("quantized", {}),
                "patched": eval_results.get("quantized", {}),
            }

        can_patch = round_idx < max_rounds
        val_ok, changed_units, _ = _run_feedback_step(
            run_dir,
            eval_results,
            auto_patch=can_patch,
            dist_ctx=dist_ctx,
            eval_comparison=eval_comparison,
        )
        if not val_ok:
            return 1
        if not changed_units:
            if dist_ctx.rank == 0:
                print(f"[quantools run] Eval gate passed at round {round_idx}: {output_dir}")
            return 0
        if not can_patch:
            if dist_ctx.rank == 0:
                print(
                    f"[quantools run] WARNING: eval gate still failing after max_fallback_rounds={max_rounds}",
                    file=sys.stderr,
                )
            return 0

    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    report = validate_checkpoint(ckpt_dir)
    _print_validation(report, ckpt_dir)
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantools", description="QuanTools Phase 1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_diag = sub.add_parser("diagnose", help="Run sensitivity diagnosis, generate recipe.yaml & 4 charts")
    p_diag.add_argument("--model", required=True, help="Path to source HuggingFace/safetensors model directory")
    p_diag.add_argument("--base-scheme", default="w4a8_kv8_head", help="Preset name or path to scheme/recipe YAML")
    p_diag.add_argument("--calib-data", default="synthetic", help="'synthetic', local .jsonl/.json/.pt/.parquet, or HF dataset")
    p_diag.add_argument("--out", required=True, help="Output run directory for metrics, recipe, and charts")
    p_diag.add_argument("--storage", choices=["rank0_scatter_gather", "shared_posix"], default=None)
    p_diag.add_argument("--top-k-e2e", type=int, default=8)
    p_diag.add_argument("--calib-samples", type=int, default=128)
    p_diag.add_argument("--forward-mode", choices=["layer_stream", "pp"], default=None)
    p_diag.add_argument("--passthrough-mtp", choices=["copy", "drop"], default=None)
    p_diag.add_argument("--ignore-mode", choices=["preserve_source", "upcast_bf16"], default=None)

    p_quant = sub.add_parser("quantize", help="Quantize full model or hot-swap selected layers from recipe.yaml")
    p_quant.add_argument("--recipe", required=True, help="Path to recipe.yaml")
    p_quant.add_argument("--layers", default=None, help="Comma-separated list of LayerUnit names for partial hot-swap")
    p_quant.add_argument("--cascade-downstream", action="store_true", help="Re-calibrate downstream layers after hot-swap")

    p_fb = sub.add_parser("feedback", help="Evaluate external eval_results.json and optionally hot-swap culprit units")
    p_fb.add_argument("--run-dir", required=True, help="Existing diagnose/run directory containing metrics.json & recipe.yaml")
    p_fb.add_argument("--eval-results", required=True, help="Path to external eval_results.json")
    p_fb.add_argument("--auto-patch", action="store_true", help="Automatically hot-swap Top-N culprit units and validate")

    p_run = sub.add_parser("run", help="Chain diagnose -> quantize -> validate (-> optional eval feedback loop)")
    p_run.add_argument("--auto", action="store_true", help="Run automated end-to-end pipeline")
    p_run.add_argument("--model", required=True, help="Path to source model directory")
    p_run.add_argument("--config", required=True, help="Path to run configuration/recipe YAML")
    p_run.add_argument("--eval-cmd", default=None, help="Optional shell command returning eval_results.json")
    p_run.add_argument("--eval-out", default=None, help="Optional path written by --eval-cmd")
    p_run.add_argument("--out", default=None, help="Optional run directory override")
    p_run.add_argument("--storage", choices=["rank0_scatter_gather", "shared_posix"], default=None)
    p_run.add_argument("--calib-data", default=None)
    p_run.add_argument("--top-k-e2e", type=int, default=8)

    p_val = sub.add_parser("validate", help="Validate an exported compressed-tensors checkpoint")
    p_val.add_argument("--checkpoint", required=True, help="Path to exported checkpoint directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        return _cmd_validate(args)

    was_initialized = dist.is_available() and dist.is_initialized()
    dist_ctx = init_dist_context()
    try:
        if args.command == "diagnose":
            return _cmd_diagnose(args, dist_ctx)
        if args.command == "quantize":
            return _cmd_quantize(args, dist_ctx)
        if args.command == "feedback":
            return _cmd_feedback(args, dist_ctx)
        if args.command == "run":
            return _cmd_run(args, dist_ctx)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (ValueError, FileNotFoundError, ImportError, RuntimeError) as exc:
        if dist_ctx.rank == 0:
            print(f"[quantools {args.command}] ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if not was_initialized and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
