from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class QuantScheme(BaseModel):
    backend: str = "native_rtn"
    algorithm: str = "rtn"
    w_bits: int = 4
    w_type: Literal["int", "float"] = "int"
    w_float_dtype: Literal["fp8_e4m3", "fp8_e5m2", "fp4_e2m1"] | None = None
    w_symmetric: bool = True
    w_strategy: Literal["tensor", "channel", "group"] = "group"
    group_size: int | None = 128
    a_bits: int | None = None
    a_type: Literal["int", "float"] | None = None
    a_symmetric: bool = True
    a_dynamic: bool = True
    a_strategy: Literal["tensor", "token"] = "token"
    ignore: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class KVCacheConfig(BaseModel):
    bits: int = 8
    type: Literal["float", "int"] = "float"
    float_dtype: Literal["fp8_e4m3", "fp8_e5m2"] = "fp8_e4m3"
    symmetric: bool = True
    dynamic: bool = False
    strategy: Literal["tensor", "token", "head", "channel", "group", "block"] = "tensor"
    group_size: int | None = None
    block_shape: list[int] | None = None
    hook_point: Literal["post_rope", "pre_rope"] = "post_rope"
    observer: Literal["minmax", "percentile", "mse"] = "minmax"
    percentile: float = 99.9


class TransformConfig(BaseModel):
    type: Literal["rotation"] = "rotation"
    method: Literal["hadamard", "quarot", "spinquant"] = "hadamard"
    scope: Literal["stage0_global", "unit_local"] = "unit_local"
    block_size: int | None = None
    mode: Literal["auto_fuse_or_online", "offline_only", "online_only"] = "auto_fuse_or_online"
    seed: int | None = None
    steps: int = 50
    lr: float = 1e-2


class OverrideRule(BaseModel):
    pattern: str
    scheme: QuantScheme | None = None
    transform: TransformConfig | None = None
    kv_cache: KVCacheConfig | None = None
    ignore_mode: Literal["preserve_source", "upcast_bf16"] | None = None
    reason: str | None = None


class EvalGateConfig(BaseModel):
    max_drop: float = 0.015
    metrics: list[str] = Field(default_factory=list)
    top_n_patch: int = 4
    max_fallback_rounds: int = 3


class ResolvedModuleConfig(BaseModel):
    unit_name: str
    module_name: str
    scheme: QuantScheme
    kv_cache: KVCacheConfig | None = None
    transform: TransformConfig | None = None
    ignore_mode: Literal["preserve_source", "upcast_bf16"] = "preserve_source"


class Recipe(BaseModel):
    version: int = 1
    model_path: str
    output_dir: str
    storage: Literal["rank0_scatter_gather", "shared_posix"] = "rank0_scatter_gather"
    passthrough_mtp: Literal["copy", "drop"] = "copy"
    ignore_mode: Literal["preserve_source", "upcast_bf16"] = "preserve_source"
    error_propagation: bool = True
    forward_mode: Literal["layer_stream", "pp"] = "layer_stream"
    calib_data: str | None = None
    calib_samples: int = 128
    defaults: QuantScheme = Field(default_factory=QuantScheme)
    kv_cache: KVCacheConfig | None = None
    stage0_transform: TransformConfig | None = None
    overrides: list[OverrideRule] = Field(default_factory=list)
    eval_gate: EvalGateConfig = Field(default_factory=EvalGateConfig)


def _dump_override_rule(rule: OverrideRule) -> dict[str, Any]:
    data: dict[str, Any] = {"pattern": rule.pattern}
    if rule.scheme is not None:
        # Preserve only explicitly set fields so incremental overrides stay minimal on reload.
        data["scheme"] = rule.scheme.model_dump(mode="json", exclude_unset=True)
    if rule.transform is not None:
        data["transform"] = rule.transform.model_dump(mode="json", exclude_unset=True)
    if rule.kv_cache is not None:
        data["kv_cache"] = rule.kv_cache.model_dump(mode="json", exclude_unset=True)
    if rule.ignore_mode is not None:
        data["ignore_mode"] = rule.ignore_mode
    if rule.reason is not None:
        data["reason"] = rule.reason
    return data


def save_recipe(recipe: Recipe, path: Path, comments: dict[str, str] | None = None) -> None:
    """Serialize a Recipe to YAML, optionally annotating overrides with human comments."""
    payload = recipe.model_dump(mode="json")
    payload["overrides"] = [_dump_override_rule(rule) for rule in recipe.overrides]
    yaml_text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)

    if comments:
        lines = yaml_text.splitlines()
        out_lines: list[str] = []
        used_keys: set[str] = set()
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith("- pattern:"):
                pattern_val = stripped.split(":", 1)[1].strip().strip("'\"")
                if pattern_val in comments:
                    indent = line[: len(line) - len(stripped)]
                    out_lines.append(f"{indent}# {comments[pattern_val]}")
                    used_keys.add(pattern_val)
            out_lines.append(line)
        header = [f"# {k}: {v}" for k, v in comments.items() if k not in used_keys]
        yaml_text = "\n".join(header + out_lines) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml_text, encoding="utf-8")


def load_recipe(path: Path) -> Recipe:
    """Load and validate a Recipe from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Empty recipe file: {path}")
    return Recipe.model_validate(raw)


def resolve_unit_config(recipe: Recipe, unit_name: str, module_name: str) -> ResolvedModuleConfig:
    """Resolve effective quantization/transform/KV config for a module by applying overrides in order."""
    scheme_data = recipe.defaults.model_dump()
    kv_cache = recipe.kv_cache.model_copy(deep=True) if recipe.kv_cache is not None else None
    transform: TransformConfig | None = None
    ignore_mode = recipe.ignore_mode

    for rule in recipe.overrides:
        if not (fnmatch.fnmatchcase(module_name, rule.pattern) or fnmatch.fnmatchcase(unit_name, rule.pattern)):
            continue
        if rule.scheme is not None:
            patch = rule.scheme.model_dump(exclude_unset=True)
            if "extra" in patch and isinstance(scheme_data.get("extra"), dict):
                merged_extra = dict(scheme_data["extra"])
                merged_extra.update(patch.pop("extra"))
                scheme_data["extra"] = merged_extra
            scheme_data.update(patch)
        if rule.transform is not None:
            if transform is None:
                transform = rule.transform.model_copy(deep=True)
            else:
                t_data = transform.model_dump()
                t_data.update(rule.transform.model_dump(exclude_unset=True))
                transform = TransformConfig.model_validate(t_data)
        if rule.kv_cache is not None:
            if kv_cache is None:
                kv_cache = rule.kv_cache.model_copy(deep=True)
            else:
                kv_data = kv_cache.model_dump()
                kv_data.update(rule.kv_cache.model_dump(exclude_unset=True))
                kv_cache = KVCacheConfig.model_validate(kv_data)
        if rule.ignore_mode is not None:
            ignore_mode = rule.ignore_mode

    return ResolvedModuleConfig(
        unit_name=unit_name,
        module_name=module_name,
        scheme=QuantScheme.model_validate(scheme_data),
        kv_cache=kv_cache,
        transform=transform,
        ignore_mode=ignore_mode,
    )
