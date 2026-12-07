from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from quantools.export.packer import TargetOverlapIndex

_VALID_GROUP_FORMATS = frozenset({"pack-quantized", "int-quantized", "float-quantized", "dense"})
_KV_TENSOR_SUFFIXES = (
    ".k_scale",
    ".v_scale",
    ".kv_scale",
    ".k_zero_point",
    ".v_zero_point",
    ".kv_zero_point",
    ".kv_block_scale",
    ".k_block_scale",
    ".v_block_scale",
    ".kv_latent_scale",
    ".k_pe_scale",
    ".kv_latent_zero_point",
    ".k_pe_zero_point",
)
_MLA_KV_SUFFIXES = (
    ".kv_latent_scale",
    ".k_pe_scale",
    ".kv_latent_zero_point",
    ".k_pe_zero_point",
)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_power_of_two(n: Any) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def _resolve_kv_dims(config: dict[str, Any], kv_scheme: dict[str, Any]) -> tuple[int | None, int | None]:
    num_heads = config.get("num_attention_heads")
    num_kv_heads = kv_scheme.get("num_kv_heads") or config.get("num_key_value_heads") or num_heads
    head_dim = kv_scheme.get("head_dim") or config.get("head_dim")
    if head_dim is None and config.get("hidden_size") and num_heads:
        head_dim = int(config["hidden_size"]) // int(num_heads)
    return (
        int(num_kv_heads) if num_kv_heads is not None else None,
        int(head_dim) if head_dim is not None else None,
    )


def _expected_kv_shape(
    strategy: str,
    num_kv_heads: int | None,
    head_dim: int | None,
    group_size: int | None,
    is_mla: bool,
) -> tuple[int, ...] | None:
    if strategy in ("tensor",):
        return (1,)
    if is_mla:
        if strategy == "head":
            return (1,)
        return None
    if num_kv_heads is None:
        return None
    if strategy == "head":
        return (num_kv_heads,)
    if head_dim is None:
        return None
    if strategy == "channel":
        return (num_kv_heads, head_dim)
    if strategy == "group":
        if group_size is None or group_size <= 0 or head_dim % group_size != 0:
            return None
        return (num_kv_heads, head_dim // group_size)
    return None


def _select_kv_scheme_for_key(key: str, root_kv: dict[str, Any]) -> dict[str, Any]:
    per_unit = root_kv.get("per_unit")
    if isinstance(per_unit, dict):
        # Longest unit prefix wins (e.g. model.layers.10 vs model.layers.1).
        for unit_name in sorted(per_unit.keys(), key=len, reverse=True):
            if key.startswith(f"{unit_name}.") or key == unit_name:
                return per_unit[unit_name]
    return root_kv


class CheckpointValidator:
    """Validates exported compressed-tensors checkpoints for integrity, shapes, and metadata consistency."""

    def validate(self, checkpoint_dir: Path) -> ValidationReport:
        ckpt = Path(checkpoint_dir)
        errors: list[str] = []
        warnings: list[str] = []

        config_path = ckpt / "config.json"
        index_path = ckpt / "model.safetensors.index.json"
        manifest_path = ckpt / "quantools_manifest.json"

        config: dict[str, Any] = {}
        if not config_path.is_file():
            errors.append(f"Missing config.json in {ckpt}")
        else:
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid config.json: {exc}")

        weight_map: dict[str, str] = {}
        if not index_path.is_file():
            errors.append(f"Missing model.safetensors.index.json in {ckpt}")
        else:
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                raw_wm = index_data.get("weight_map")
                if not isinstance(raw_wm, dict):
                    errors.append("model.safetensors.index.json missing 'weight_map' dictionary")
                else:
                    weight_map = {str(k): str(v) for k, v in raw_wm.items()}
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid model.safetensors.index.json: {exc}")

        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid quantools_manifest.json: {exc}")

        qcfg = config.get("quantization_config") if isinstance(config, dict) else None
        if not isinstance(qcfg, dict):
            errors.append("config.json missing 'quantization_config' dictionary")
            return ValidationReport(ok=False, errors=errors, warnings=warnings)

        if qcfg.get("quant_method") != "compressed-tensors":
            errors.append(
                f"Expected quantization_config.quant_method == 'compressed-tensors', got {qcfg.get('quant_method')!r}"
            )

        # 1. Inspect every referenced shard once: existence, key presence, NaN/Inf, and tensor specs.
        keys_by_shard: dict[str, list[str]] = {}
        for tkey, shard_rel in weight_map.items():
            keys_by_shard.setdefault(shard_rel, []).append(tkey)

        tensor_shapes: dict[str, tuple[int, ...]] = {}
        tensor_dtypes: dict[str, torch.dtype] = {}
        weight_shape_values: dict[str, tuple[int, ...]] = {}

        for shard_rel in sorted(keys_by_shard):
            shard_path = ckpt / shard_rel
            if not shard_path.is_file():
                errors.append(f"Missing shard file referenced in weight_map: {shard_rel}")
                continue
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                present_keys = set(f.keys())
                indexed_keys = set(keys_by_shard[shard_rel])
                for expected_key in keys_by_shard[shard_rel]:
                    if expected_key not in present_keys:
                        errors.append(f"Missing tensor key {expected_key!r} in shard {shard_rel}")
                unindexed_keys = sorted(present_keys - indexed_keys)
                if unindexed_keys:
                    errors.append(
                        f"Unindexed tensor(s) {unindexed_keys} found in shard {shard_rel} but missing from weight_map"
                    )
                for key in sorted(present_keys):
                    tensor = f.get_tensor(key)
                    tensor_shapes[key] = tuple(int(d) for d in tensor.shape)
                    tensor_dtypes[key] = tensor.dtype
                    if key.endswith(".weight_shape"):
                        weight_shape_values[key] = tuple(int(d) for d in tensor.tolist())
                    if tensor.is_floating_point():
                        t_f32 = tensor.to(torch.float32)
                        finite_mask = torch.isfinite(t_f32)
                        if not bool(finite_mask.all().item()):
                            n_nan = int(torch.isnan(t_f32).sum().item())
                            n_inf = int(torch.isinf(t_f32).sum().item())
                            errors.append(
                                f"Tensor {key!r} in shard {shard_rel} contains non-finite values "
                                f"(NaN={n_nan}, Inf={n_inf})."
                            )

        # 2. Validate pack-quantized tensors & stale scale invariants.
        for key, shape in tensor_shapes.items():
            if not key.endswith(".weight_packed"):
                continue
            stem = key[: -len(".weight_packed")]
            if tensor_dtypes[key] != torch.int32:
                errors.append(f"Packed weight {key!r} must have dtype int32, got {tensor_dtypes[key]}")
            shape_key = f"{stem}.weight_shape"
            if shape_key not in weight_shape_values:
                errors.append(f"Missing {shape_key!r} for pack-quantized weight {key!r}")
            else:
                if tensor_dtypes[shape_key] != torch.int64:
                    errors.append(f"{shape_key!r} must have dtype int64, got {tensor_dtypes[shape_key]}")
                orig_shape = weight_shape_values[shape_key]
                expected_packed_cols = math.ceil(orig_shape[-1] / 8)
                if len(orig_shape) != len(shape) or orig_shape[:-1] != shape[:-1] or shape[-1] != expected_packed_cols:
                    errors.append(
                        f"Packed tensor {key!r} shape {shape} does not match weight_shape {orig_shape} "
                        f"(expected trailing dim {expected_packed_cols})"
                    )
            if f"{stem}.weight_scale" not in weight_map:
                errors.append(f"Missing {stem + '.weight_scale'!r} for pack-quantized weight {key!r}")

        # 3. Validate config_groups & ignore consistency (no overlap, valid formats, no stale scale_inv on dense).
        raw_groups = qcfg.get("config_groups", {})
        if isinstance(raw_groups, dict):
            group_items = list(raw_groups.items())
        elif isinstance(raw_groups, list):
            group_items = [(str(g.get("group_name", f"group_{i}")), g) for i, g in enumerate(raw_groups)]
        else:
            errors.append("quantization_config.config_groups must be a dict")
            group_items = []

        ignore_list = qcfg.get("ignore") or []
        ignore_set = {str(x) for x in ignore_list}
        for ign in ignore_list:
            ign_str = str(ign)
            has_exact = ign_str in weight_map
            has_prefix = any(k.startswith(f"{ign_str}.") for k in weight_map)
            if not has_exact and not has_prefix:
                errors.append(f"Dangling ignore target {ign_str!r} has no matching tensors in weight_map")

        num_hidden_layers = config.get("num_hidden_layers")
        if isinstance(num_hidden_layers, int) and not isinstance(num_hidden_layers, bool) and num_hidden_layers > 0:
            for layer_idx in range(num_hidden_layers):
                token = f"layers.{layer_idx}."
                if not any(k.startswith(token) or f".{token}" in k for k in weight_map):
                    errors.append(
                        f"Missing decoder layer {layer_idx} (no tensors matching '{token}' in weight_map "
                        f"for num_hidden_layers={num_hidden_layers})"
                    )

        overlap_idx = TargetOverlapIndex()

        for gname, gspec in group_items:
            if not isinstance(gspec, dict):
                errors.append(f"config_group {gname!r} must be a dictionary")
                continue
            fmt = gspec.get("format")
            if fmt not in _VALID_GROUP_FORMATS:
                errors.append(f"config_group {gname!r} has invalid format {fmt!r}")

            targets = gspec.get("targets") or []
            for target in targets:
                conflict = overlap_idx.find_overlap(target)
                if conflict is not None:
                    prev_target, prev_group = conflict
                    errors.append(
                        f"Overlapping target {target!r} in config_groups: "
                        f"conflicts with {prev_target!r} in {prev_group!r} (new group {gname!r})"
                    )
                else:
                    overlap_idx.add(target, gname)

                ign_conflict = next(
                    (
                        ign
                        for ign in ignore_set
                        if target == ign or target.startswith(f"{ign}.") or ign.startswith(f"{target}.")
                    ),
                    None,
                )
                if ign_conflict is not None and fmt != "dense":
                    errors.append(
                        f"Conflicting config: ignored target {ign_conflict!r} overlaps with "
                        f"quantized target {target!r} (format {fmt!r}) in group {gname!r}"
                    )

                if fmt == "dense" and f"{target}.weight_scale_inv" in weight_map:
                    errors.append(
                        f"Stale weight_scale_inv key {target + '.weight_scale_inv'!r} found for dense target {target!r}"
                    )

                is_unit_prefix = any(
                    k.startswith(f"{target}.") and "." in k[len(target) + 1 :]
                    for k in weight_map
                )
                if not is_unit_prefix:
                    if fmt == "pack-quantized":
                        for req_suffix in (".weight_packed", ".weight_shape", ".weight_scale"):
                            req_key = f"{target}{req_suffix}"
                            if req_key not in weight_map:
                                errors.append(
                                    f"Missing {req_key!r} for pack-quantized target {target!r} in group {gname!r}"
                                )
                    elif fmt in ("int-quantized", "float-quantized"):
                        for req_suffix in (".weight", ".weight_scale"):
                            req_key = f"{target}{req_suffix}"
                            if req_key not in weight_map:
                                errors.append(
                                    f"Missing {req_key!r} for {fmt} target {target!r} in group {gname!r}"
                                )
                    elif fmt == "dense" and f"{target}.weight" not in weight_map:
                        errors.append(
                            f"Missing {target + '.weight'!r} for dense target {target!r} in group {gname!r}"
                        )

        for rec in manifest.get("ignore_records", []):
            target = rec.get("target")
            imode = rec.get("ignore_mode")
            if imode == "upcast_bf16" and target:
                if f"{target}.weight_scale_inv" in weight_map:
                    errors.append(
                        f"Stale weight_scale_inv found for upcast_bf16 ignored target {target!r}"
                    )
                w_key = f"{target}.weight"
                if w_key in tensor_dtypes and tensor_dtypes[w_key] != torch.bfloat16:
                    errors.append(
                        f"Expected bfloat16 dtype for upcast_bf16 target {w_key!r}, got {tensor_dtypes[w_key]}"
                    )

        # 4. Validate KV cache scheme vs KV scale/zero-point tensor shapes.
        kv_scheme = qcfg.get("kv_cache_scheme")
        kv_keys = [k for k in weight_map if k.endswith(_KV_TENSOR_SUFFIXES)]
        if kv_scheme is None:
            if kv_keys:
                warnings.append(f"Found KV cache scale tensors {kv_keys} while kv_cache_scheme is null")
        elif not isinstance(kv_scheme, dict):
            errors.append("quantization_config.kv_cache_scheme must be a dict or null")
        else:
            has_static_scheme = False
            per_unit = kv_scheme.get("per_unit")
            scheme_candidates = list(per_unit.values()) if isinstance(per_unit, dict) else [kv_scheme]
            for cand in scheme_candidates:
                if not bool(cand.get("dynamic", False)) and cand.get("strategy") not in ("token", "block"):
                    has_static_scheme = True

            for kkey in kv_keys:
                eff_kv = _select_kv_scheme_for_key(kkey, kv_scheme)
                strategy = str(eff_kv.get("strategy", "tensor"))
                is_dynamic = bool(eff_kv.get("dynamic", False) or strategy in ("token", "block"))
                if is_dynamic:
                    errors.append(
                        f"Dynamic KV strategy {strategy!r} (dynamic=True) must not have static KV tensor "
                        f"{kkey!r} (shape={tensor_shapes.get(kkey)})"
                    )
                    continue

                if kkey not in tensor_shapes:
                    continue
                actual_shape = tensor_shapes[kkey]
                is_mla = bool(eff_kv.get("is_mla", False) or kkey.endswith(_MLA_KV_SUFFIXES) or ("kv_lora_rank" in config))
                cfg_kv_heads = config.get("num_key_value_heads")
                scheme_kv_heads = eff_kv.get("num_kv_heads")
                if not is_mla and cfg_kv_heads is not None and scheme_kv_heads is not None and int(cfg_kv_heads) != int(scheme_kv_heads):
                    errors.append(
                        f"KV num_kv_heads mismatch for {kkey!r}: config.json has {cfg_kv_heads}, "
                        f"kv_cache_scheme has {scheme_kv_heads}"
                    )
                num_kv_heads, head_dim = _resolve_kv_dims(config, eff_kv)
                group_size = eff_kv.get("group_size")
                if strategy == "group" and not is_mla:
                    if group_size is None or int(group_size) <= 0:
                        errors.append(f"Static KV group strategy requires positive group_size for {kkey!r}")
                        continue
                    if head_dim is not None and head_dim % int(group_size) != 0:
                        errors.append(
                            f"KV head_dim ({head_dim}) is not divisible by group_size ({group_size}) for {kkey!r}"
                        )
                        continue

                expected_shape = _expected_kv_shape(
                    strategy=strategy,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    group_size=int(group_size) if group_size is not None else None,
                    is_mla=is_mla,
                )
                if expected_shape is not None and actual_shape != expected_shape:
                    errors.append(
                        f"KV scale tensor {kkey!r} has shape {actual_shape}, expected {expected_shape} "
                        f"for strategy={strategy!r} (num_kv_heads={num_kv_heads}, head_dim={head_dim})"
                    )
                elif is_mla and strategy in ("channel", "group") and len(actual_shape) != 1:
                    errors.append(
                        f"MLA KV scale tensor {kkey!r} for strategy={strategy!r} must be 1D, got shape {actual_shape}"
                    )

            if has_static_scheme and not kv_keys:
                errors.append("Static kv_cache_scheme declared but no KV scale tensors exist in weight_map")

        # 5. Validate online rotation transforms.
        transforms = qcfg.get("quantools_transforms") or []
        if not isinstance(transforms, list):
            errors.append("quantization_config.quantools_transforms must be a list")
        else:
            for tr in transforms:
                if not isinstance(tr, dict):
                    errors.append(f"Transform entry must be a dict, got {type(tr)}")
                    continue
                tr_type = tr.get("type")
                if tr_type == "orthogonal":
                    wkey = tr.get("weight_key")
                    if not isinstance(wkey, str) or wkey not in weight_map:
                        errors.append(
                            f"Online orthogonal transform for target {tr.get('target')!r} references "
                            f"missing weight_key {wkey!r} not found in weight_map"
                        )
                    elif wkey in tensor_shapes:
                        shp = tensor_shapes[wkey]
                        if len(shp) != 2 or shp[0] != shp[1]:
                            errors.append(
                                f"Orthogonal transform weight_key {wkey!r} must be square 2D, got shape {shp}"
                            )
                elif tr_type == "hadamard":
                    if not _is_power_of_two(tr.get("block_size")):
                        errors.append(
                            f"Online Hadamard transform for target {tr.get('target')!r} has invalid "
                            f"block_size={tr.get('block_size')!r} (must be positive power of 2)"
                        )

        return ValidationReport(ok=len(errors) == 0, errors=errors, warnings=warnings)


def validate_checkpoint(checkpoint_dir: Path) -> ValidationReport:
    """Validate an exported compressed-tensors checkpoint directory."""
    return CheckpointValidator().validate(checkpoint_dir)
