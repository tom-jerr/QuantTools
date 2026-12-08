from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from quantools.export.packer import TargetOverlapIndex
from quantools.schema.recipe import Recipe
from quantools.topology.adapter import ModelTopology

_PASSTHROUGH_SHARD_NAME = "passthrough.safetensors"
_PASSTHROUGH_META_NAME = "passthrough.meta.json"


def _sanitize_unit_name(unit_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", unit_name)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    save_file(cpu_tensors, tmp_path)
    os.replace(tmp_path, path)


def compute_stage0_r1_signature(recipe: Recipe) -> dict[str, Any] | None:
    """Return canonical JSON-serializable Stage-0 global R1 configuration for compatibility checks."""
    base_sig = recipe.stage0_transform.model_dump(mode="json") if recipe.stage0_transform is not None else None
    stage0_overrides = [
        {
            "pattern": rule.pattern,
            "transform": rule.transform.model_dump(mode="json"),
        }
        for rule in recipe.overrides
        if rule.transform is not None and rule.transform.scope == "stage0_global"
    ]
    if not stage0_overrides:
        return base_sig
    return {
        "stage0_transform": base_sig,
        "stage0_overrides": stage0_overrides,
    }


def compute_stage0_r1_hash(recipe: Recipe) -> str:
    """Compute deterministic SHA-256 fingerprint of a Recipe's Stage-0 global R1 transform."""
    sig = compute_stage0_r1_signature(recipe)
    canonical = json.dumps(sig, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_hotswap_compatibility(prev_manifest_path: Path, new_recipe: Recipe) -> None:
    """Verify Stage-0 global R1 transform matches prior checkpoint manifest before hot-swap."""
    manifest_path = Path(prev_manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Previous checkpoint manifest not found: {manifest_path}")

    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prev_sig = prev_manifest.get("stage0_r1_config")
    prev_hash = prev_manifest.get("stage0_r1_hash")
    if prev_hash is None:
        prev_canonical = json.dumps(prev_sig, sort_keys=True, separators=(",", ":"))
        prev_hash = hashlib.sha256(prev_canonical.encode("utf-8")).hexdigest()

    new_sig = compute_stage0_r1_signature(new_recipe)
    new_hash = compute_stage0_r1_hash(new_recipe)
    if prev_hash != new_hash:
        raise ValueError(
            f"Hot-swap incompatible with prior checkpoint ({manifest_path}): "
            f"Stage-0 global R1 transform changed from {prev_sig!r} (hash={prev_hash[:12]}) "
            f"to {new_sig!r} (hash={new_hash[:12]}). "
            "Stage-0 R1 modifies the global residual stream across all layers; "
            "revert stage0_transform to match the prior run or run full quantization in a clean directory."
        )


def _normalize_unit_config_groups(unit_name: str, raw_groups: Any) -> dict[str, dict[str, Any]]:
    if raw_groups is None:
        return {}
    if isinstance(raw_groups, dict):
        return {str(k): dict(v) for k, v in raw_groups.items()}
    if isinstance(raw_groups, list):
        out: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(raw_groups):
            g = dict(item)
            gname = str(g.pop("group_name", f"{unit_name}:group_{idx}"))
            out[gname] = g
        return out
    raise TypeError(f"Unexpected config_groups type in meta for {unit_name!r}: {type(raw_groups)}")


def _merge_kv_schemes(
    kv_by_unit: dict[str, dict[str, Any]],
    topology: ModelTopology,
) -> dict[str, Any] | None:
    if not kv_by_unit:
        return None
    normalized: dict[str, dict[str, Any]] = {}
    for uname, scheme in kv_by_unit.items():
        entry = dict(scheme)
        entry.setdefault("num_kv_heads", topology.num_kv_heads)
        entry.setdefault("head_dim", topology.head_dim)
        entry.setdefault("is_mla", topology.is_mla)
        normalized[uname] = entry

    unique_jsons = {json.dumps(v, sort_keys=True) for v in normalized.values()}
    first = copy.deepcopy(next(iter(normalized.values())))
    if len(unique_jsons) == 1:
        return first
    first["per_unit"] = normalized
    return first


class ShardExporter:
    """Per-unit compressed-tensors shard writer and O(1) hot-swap checkpoint merger."""

    def __init__(self, output_dir: Path, source_config: dict[str, Any]) -> None:
        self.output_dir = Path(output_dir)
        self.shards_dir = self.output_dir / "shards"
        self.source_config = copy.deepcopy(source_config)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

    def shard_path_for(self, unit_name: str) -> Path:
        safe_name = _sanitize_unit_name(unit_name)
        return self.shards_dir / f"unit_{safe_name}.safetensors"

    def meta_path_for(self, unit_name: str) -> Path:
        safe_name = _sanitize_unit_name(unit_name)
        return self.shards_dir / f"unit_{safe_name}.meta.json"

    def write_unit_shard(
        self,
        unit_name: str,
        tensors: dict[str, torch.Tensor],
        meta: dict[str, Any],
    ) -> Path:
        """Write one LayerUnit's safetensors shard and metadata without touching other units."""
        shard_path = self.shard_path_for(unit_name)
        meta_path = self.meta_path_for(unit_name)
        _atomic_save_safetensors(tensors, shard_path)

        total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        norm_meta = {
            "unit_name": unit_name,
            "shard_file": f"shards/{shard_path.name}",
            "tensor_keys": sorted(tensors.keys()),
            "total_bytes": int(total_bytes),
            "config_groups": _normalize_unit_config_groups(unit_name, meta.get("config_groups")),
            "ignore": list(meta.get("ignore", [])),
            "ignore_records": list(meta.get("ignore_records", [])),
            "kv_scheme": meta.get("kv_scheme"),
            "online_transforms": list(meta.get("online_transforms", [])),
            "fused_records": list(meta.get("fused_records", [])),
            "warnings": list(meta.get("warnings", [])),
            "ignore_mode": meta.get("ignore_mode"),
        }
        _atomic_write_text(meta_path, json.dumps(norm_meta, indent=2) + "\n")
        return shard_path

    def _collect_ordered_metas(self, topology: ModelTopology) -> list[dict[str, Any]]:
        metas_by_unit: dict[str, dict[str, Any]] = {}
        for meta_path in sorted(self.shards_dir.glob("unit_*.meta.json")):
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            metas_by_unit[str(data["unit_name"])] = data

        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for unit in topology.units:
            if unit.name in metas_by_unit:
                ordered.append(metas_by_unit[unit.name])
                seen.add(unit.name)
        for uname in sorted(metas_by_unit):
            if uname not in seen:
                ordered.append(metas_by_unit[uname])
        return ordered

    def finalize(
        self,
        recipe: Recipe,
        topology: ModelTopology,
        passthrough_tensors: dict[str, torch.Tensor] | None = None,
        warnings: list[str] | None = None,
        allow_partial: bool = False,
    ) -> Path:
        """O(1)-merge shard metadata into index, config.json, and quantools_manifest.json."""
        manifest_path = self.output_dir / "quantools_manifest.json"
        if manifest_path.exists():
            check_hotswap_compatibility(manifest_path, recipe)

        ordered_metas = self._collect_ordered_metas(topology)
        if not allow_partial:
            present_units = {str(m["unit_name"]) for m in ordered_metas}
            missing_units = [u.name for u in topology.units if u.name not in present_units]
            if missing_units:
                raise ValueError(
                    f"Missing unit shards for topology units {missing_units}; "
                    "write all units or pass allow_partial=True."
                )

        weight_map: dict[str, str] = {}
        total_size = 0
        merged_groups: dict[str, dict[str, Any]] = {}
        overlap_idx = TargetOverlapIndex()
        merged_ignore: list[str] = []
        merged_ignore_records: list[dict[str, Any]] = []
        kv_by_unit: dict[str, dict[str, Any]] = {}
        merged_online_transforms: list[dict[str, Any]] = []
        merged_fused_records: list[dict[str, Any]] = []
        merged_warnings: list[str] = []
        unit_summaries: list[dict[str, Any]] = []

        for meta in ordered_metas:
            uname = str(meta["unit_name"])
            shard_rel = str(meta["shard_file"])
            tkeys = list(meta.get("tensor_keys", []))
            tbytes = int(meta.get("total_bytes", 0))
            total_size += tbytes
            unit_summaries.append(
                {
                    "unit_name": uname,
                    "shard_file": shard_rel,
                    "tensor_count": len(tkeys),
                    "total_bytes": tbytes,
                }
            )

            for key in tkeys:
                if key in weight_map:
                    raise ValueError(
                        f"Duplicate tensor key {key!r} across unit shards: "
                        f"{weight_map[key]!r} vs {shard_rel!r}"
                    )
                weight_map[key] = shard_rel

            for raw_gname, gspec in _normalize_unit_config_groups(uname, meta.get("config_groups")).items():
                gname = raw_gname if raw_gname not in merged_groups else f"{uname}:{raw_gname}"
                for target in gspec.get("targets", []):
                    conflict = overlap_idx.find_overlap(target)
                    if conflict is not None:
                        prev_target, prev_group = conflict
                        raise ValueError(
                            f"Overlapping target {target!r} across config_groups: "
                            f"conflicts with {prev_target!r} in {prev_group!r} (new group {gname!r})"
                        )
                    overlap_idx.add(target, gname)
                merged_groups[gname] = gspec

            for item in meta.get("ignore", []):
                if item not in merged_ignore:
                    merged_ignore.append(item)
            merged_ignore_records.extend(meta.get("ignore_records", []))

            if meta.get("kv_scheme") is not None:
                kv_by_unit[uname] = dict(meta["kv_scheme"])

            merged_online_transforms.extend(meta.get("online_transforms", []))
            merged_fused_records.extend(meta.get("fused_records", []))
            for w in meta.get("warnings", []):
                if w not in merged_warnings:
                    merged_warnings.append(w)

        passthrough_keys: list[str] = []
        pt_shard_path = self.shards_dir / _PASSTHROUGH_SHARD_NAME
        pt_meta_path = self.shards_dir / _PASSTHROUGH_META_NAME
        if passthrough_tensors:
            _atomic_save_safetensors(passthrough_tensors, pt_shard_path)
            pt_keys = sorted(passthrough_tensors.keys())
            pt_bytes = sum(t.numel() * t.element_size() for t in passthrough_tensors.values())
            _atomic_write_text(
                pt_meta_path,
                json.dumps(
                    {
                        "shard_file": f"shards/{_PASSTHROUGH_SHARD_NAME}",
                        "tensor_keys": pt_keys,
                        "total_bytes": int(pt_bytes),
                    },
                    indent=2,
                )
                + "\n",
            )
            for key in pt_keys:
                if key in weight_map:
                    raise ValueError(f"Passthrough tensor key {key!r} collides with quantized unit shard")
                weight_map[key] = f"shards/{_PASSTHROUGH_SHARD_NAME}"
            total_size += int(pt_bytes)
            passthrough_keys = pt_keys
        elif pt_meta_path.exists() and recipe.passthrough_mtp == "copy":
            pt_meta = json.loads(pt_meta_path.read_text(encoding="utf-8"))
            for key in pt_meta.get("tensor_keys", []):
                if key not in weight_map:
                    weight_map[key] = str(pt_meta["shard_file"])
                passthrough_keys.append(key)
            total_size += int(pt_meta.get("total_bytes", 0))

        for w in warnings or []:
            if w not in merged_warnings:
                merged_warnings.append(w)

        merged_kv_scheme = _merge_kv_schemes(kv_by_unit, topology)

        index_payload = {
            "metadata": {"total_size": int(total_size)},
            "weight_map": weight_map,
        }
        _atomic_write_text(
            self.output_dir / "model.safetensors.index.json",
            json.dumps(index_payload, indent=2) + "\n",
        )

        out_config = copy.deepcopy(self.source_config)
        lm_head_independent = any(
            k.startswith("lm_head.") for k in weight_map
        ) and (
            any(
                any(t == "lm_head" or t.startswith("lm_head.") for t in g.get("targets", []))
                for g in merged_groups.values()
            )
            or any(
                tr.get("target") == "lm_head" or str(tr.get("target", "")).startswith("lm_head.")
                for tr in merged_online_transforms
            )
            or any(
                rec.get("unit") == "lm_head" or rec.get("role") == "R1"
                for rec in merged_fused_records
            )
        )
        if lm_head_independent and out_config.get("tie_word_embeddings"):
            out_config["tie_word_embeddings"] = False
        out_config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "config_groups": merged_groups,
            "ignore": merged_ignore,
            "kv_cache_scheme": merged_kv_scheme,
            "quantools_transforms": merged_online_transforms,
        }
        _atomic_write_text(
            self.output_dir / "config.json",
            json.dumps(out_config, indent=2) + "\n",
        )

        manifest_payload = {
            "quantools_version": "0.1.0",
            "recipe_version": recipe.version,
            "stage0_r1_config": compute_stage0_r1_signature(recipe),
            "stage0_r1_hash": compute_stage0_r1_hash(recipe),
            "units": unit_summaries,
            "ignore": merged_ignore,
            "ignore_records": merged_ignore_records,
            "fused_transforms": merged_fused_records,
            "online_transforms": merged_online_transforms,
            "kv_cache_scheme": merged_kv_scheme,
            "passthrough_keys": passthrough_keys,
            "warnings": merged_warnings,
            "topology": {
                "model_type": topology.model_type,
                "num_layers": topology.num_layers,
                "num_kv_heads": topology.num_kv_heads,
                "head_dim": topology.head_dim,
                "hidden_size": topology.hidden_size,
                "is_mla": topology.is_mla,
                "tie_word_embeddings": topology.tie_word_embeddings,
            },
        }
        _atomic_write_text(manifest_path, json.dumps(manifest_payload, indent=2) + "\n")
        return self.output_dir
