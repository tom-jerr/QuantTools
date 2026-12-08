from __future__ import annotations

import fnmatch
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from quantools.backends.native_rtn import (
    _apply_rmsnorm,
    _compute_mla_sdpa,
    _infer_mla_kv_rank,
    apply_qk_norm_and_rope,
    fake_quantize_tensor,
    maybe_apply_unit_rotation,
    quantize_tensor_with_params,
)
from quantools.diagnostics.metrics import (
    compute_kl_and_ppl,
    compute_mu_ratio,
    compute_output_error,
    compute_weight_error,
)
from quantools.distributed.engine import LayerStreamingEngine, _recv_tensor_dict, _send_tensor_dict, partition_layers
from quantools.io.loader import LazyShardLoader
from quantools.schema.recipe import KVCacheConfig, QuantScheme, Recipe, ResolvedModuleConfig, resolve_unit_config
from quantools.schema.types import ActivationBatch, LayerUnit, UnitMetrics
from quantools.transforms.rotation import apply_block_hadamard, apply_online_transforms, apply_unit_rotation

_CANONICAL_COMPONENTS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "kv_cache",
    "moe_router",
    "shared_expert",
    "routed_experts_p95",
    "lm_head",
)


@dataclass
class DiagnosticReport:
    unit_metrics: list[UnitMetrics]
    component_matrix: dict[str, dict[str, float]]
    topk_e2e: dict[str, dict[str, float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_metrics": [asdict(m) for m in self.unit_metrics],
            "component_matrix": self.component_matrix,
            "topk_e2e": self.topk_e2e,
            "metadata": self.metadata,
        }

    def save_json(self, path: Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiagnosticReport:
        return cls(
            unit_metrics=[UnitMetrics(**item) for item in data.get("unit_metrics", [])],
            component_matrix={
                str(comp): {str(u): float(v) for u, v in row.items()}
                for comp, row in (data.get("component_matrix") or {}).items()
            },
            topk_e2e={
                str(u): {str(k): float(v) for k, v in vals.items()}
                for u, vals in (data.get("topk_e2e") or {}).items()
            },
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def load_json(cls, path: Path) -> DiagnosticReport:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _find_key_ending(weights: dict[str, torch.Tensor], suffixes: tuple[str, ...]) -> str | None:
    for suffix in suffixes:
        for key in weights:
            if key.endswith(suffix):
                return key
    return None


def _has_online_transform(
    targets: set[str],
    location: str,
    online_transforms: list[dict[str, Any]],
) -> bool:
    return any(tr.get("target") in targets and tr.get("location") == location for tr in online_transforms)


def _linear_op(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    scheme: QuantScheme | None = None,
    online_transforms: list[dict[str, Any]] | None = None,
    target_aliases: set[str] | None = None,
    weights_ctx: dict[str, torch.Tensor] | None = None,
    apply_unfused_weight_rot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FP or fake-quantized linear projection, returning (y_out, w_q, x_rot_pre_q, w_rot_pre_q)."""
    x_eff = x.to(torch.float32)
    w_eff = w.to(device=x_eff.device, dtype=torch.float32)
    x_rot = x_eff
    w_rot = w_eff

    if scheme is not None and not scheme.ignore:
        if online_transforms and target_aliases and weights_ctx is not None:
            x_eff = apply_online_transforms(x_eff, target_aliases, "input", weights_ctx, online_transforms)
            x_rot = x_eff
            if apply_unfused_weight_rot:
                w_eff = apply_online_transforms(w_eff, target_aliases, "input", weights_ctx, online_transforms)
                w_rot = w_eff
        if scheme.a_bits is not None:
            x_eff = fake_quantize_tensor(x_eff, scheme, is_activation=True).to(torch.float32)
        w_eff = fake_quantize_tensor(w_eff, scheme, is_activation=False).to(torch.float32)

    if x_eff.numel() == 0:
        out_shape = (*x_eff.shape[:-1], int(w_eff.shape[0]))
        y = torch.empty(out_shape, device=x_eff.device, dtype=torch.float32)
    else:
        y = x_eff @ w_eff.T
        if bias is not None:
            y = y + bias.to(device=y.device, dtype=torch.float32)

    if scheme is not None and not scheme.ignore and online_transforms and target_aliases and weights_ctx is not None:
        y = apply_online_transforms(y, target_aliases, "output", weights_ctx, online_transforms)
    return y, w_eff, x_rot, w_rot


def _fake_quant_kv_tensor(
    t: torch.Tensor,
    kv_cfg: KVCacheConfig,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    if t.numel() == 0:
        return t
    orig_shape = t.shape
    t_f = t.to(torch.float32)
    strat = kv_cfg.strategy
    float_dtype = kv_cfg.float_dtype if kv_cfg.type == "float" else None

    if strat in ("tensor", "token"):
        _, _, _, deq = quantize_tensor_with_params(
            t_f.reshape(-1, t_f.shape[-1]),
            bits=kv_cfg.bits,
            qtype=kv_cfg.type,
            float_dtype=float_dtype,
            symmetric=kv_cfg.symmetric,
            strategy=strat,
        )
        return deq.reshape(orig_shape)

    t_3d = t_f.reshape(-1, num_kv_heads, head_dim)
    if strat == "head":
        # Per-head scalar scale across tokens and head_dim
        h_flat = t_3d.permute(1, 0, 2).reshape(num_kv_heads, -1)
        _, _, _, deq_h = quantize_tensor_with_params(
            h_flat,
            bits=kv_cfg.bits,
            qtype=kv_cfg.type,
            float_dtype=float_dtype,
            symmetric=kv_cfg.symmetric,
            strategy="channel",
        )
        return deq_h.reshape(num_kv_heads, -1, head_dim).permute(1, 0, 2).reshape(orig_shape)

    if strat == "channel":
        c_flat = t_3d.reshape(-1, num_kv_heads * head_dim).T
        _, _, _, deq_c = quantize_tensor_with_params(
            c_flat,
            bits=kv_cfg.bits,
            qtype=kv_cfg.type,
            float_dtype=float_dtype,
            symmetric=kv_cfg.symmetric,
            strategy="channel",
        )
        return deq_c.T.reshape(orig_shape)

    if strat == "group":
        gs = kv_cfg.group_size or 32
        _, _, _, deq_g = quantize_tensor_with_params(
            t_3d.reshape(-1, head_dim),
            bits=kv_cfg.bits,
            qtype=kv_cfg.type,
            float_dtype=float_dtype,
            symmetric=kv_cfg.symmetric,
            strategy="group",
            group_size=gs,
        )
        return deq_g.reshape(orig_shape)

    # 2D block strategy [block_t, block_d]
    bt, bd = kv_cfg.block_shape or [16, min(32, head_dim)]
    if bt <= 0 or bd <= 0:
        raise ValueError(f"KV block_shape must be positive, got {[bt, bd]}")
    n_tok = t_3d.shape[0]
    pad_t = (-n_tok) % bt
    pad_d = (-head_dim) % bd
    padded = F.pad(t_3d, (0, pad_d, 0, 0, 0, pad_t)) if (pad_t > 0 or pad_d > 0) else t_3d
    nt_blk = padded.shape[0] // bt
    nd_blk = padded.shape[2] // bd
    blk = padded.reshape(nt_blk, bt, num_kv_heads, nd_blk, bd).permute(0, 2, 3, 1, 4).reshape(-1, bt * bd)
    _, _, _, deq_b = quantize_tensor_with_params(
        blk,
        bits=kv_cfg.bits,
        qtype=kv_cfg.type,
        float_dtype=float_dtype,
        symmetric=kv_cfg.symmetric,
        strategy="channel",
    )
    restored = (
        deq_b.reshape(nt_blk, num_kv_heads, nd_blk, bt, bd)
        .permute(0, 3, 1, 2, 4)
        .reshape(-1, num_kv_heads, nd_blk * bd)
    )
    return restored[:n_tok, :, :head_dim].reshape(orig_shape)


def _attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    b, s, q_dim = q.shape
    num_q_heads = max(1, q_dim // head_dim)
    eff_kv_heads = max(1, min(num_kv_heads, int(k.shape[-1]) // head_dim))
    q_h = q.reshape(b, s, num_q_heads, head_dim).transpose(1, 2)
    k_h = k.reshape(b, s, eff_kv_heads, head_dim).transpose(1, 2)
    v_h = v.reshape(b, s, eff_kv_heads, head_dim).transpose(1, 2)

    if eff_kv_heads != num_q_heads and num_q_heads % eff_kv_heads == 0:
        rep = num_q_heads // eff_kv_heads
        k_h = k_h.repeat_interleave(rep, dim=1)
        v_h = v_h.repeat_interleave(rep, dim=1)
    elif k_h.shape[1] != q_h.shape[1]:
        return q

    out = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=(s > 1))
    return out.transpose(1, 2).reshape(b, s, q_dim)


def _has_explicit_override(recipe: Recipe, unit_name: str, key: str) -> bool:
    stem = key[:-len(".weight")] if key.endswith(".weight") else key
    return any(
        fnmatch.fnmatchcase(stem, r.pattern) or fnmatch.fnmatchcase(unit_name, r.pattern)
        for r in recipe.overrides
    )


def _resolve_unit_schemes(
    recipe: Recipe,
    unit: LayerUnit,
    weights: dict[str, torch.Tensor],
) -> tuple[ResolvedModuleConfig, dict[str, QuantScheme]]:
    primary_cfg = resolve_unit_config(recipe, unit.name, unit.name)
    schemes: dict[str, QuantScheme] = {}
    for key, w in weights.items():
        if key.endswith(".weight") and w.ndim == 2:
            stem = key[: -len(".weight")]
            schemes[key] = resolve_unit_config(recipe, unit.name, stem).scheme
    return primary_cfg, schemes


def _summarize_submodules(
    sub_records: list[tuple[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, float]]] = {}
    for comp, stats in sub_records:
        grouped.setdefault(comp, []).append(stats)

    summary: dict[str, dict[str, float]] = {}
    for comp, items in grouped.items():
        if comp == "routed_expert":
            rel_vals = sorted(it["weight_rel_l2"] for it in items)
            mu_vals = sorted(it["mu_ratio_max_mean"] for it in items)
            mse_vals = sorted(it["output_mse"] for it in items)
            sqnr_vals = sorted(it["output_sqnr_db"] for it in items)
            idx95 = min(len(items) - 1, math.ceil(0.95 * len(items)) - 1)
            idx05 = max(0, len(items) - 1 - idx95)
            summary["routed_experts_p95"] = {
                "weight_rel_l2": rel_vals[idx95],
                "mu_ratio_max_mean": mu_vals[idx95],
                "output_mse": mse_vals[idx95],
                "output_sqnr_db": sqnr_vals[idx05],
                "weight_sqnr_db": sorted(it["weight_sqnr_db"] for it in items)[idx05],
                "score": rel_vals[idx95],
            }
            continue

        avg = {
            k: sum(it[k] for it in items) / len(items)
            for k in items[0]
        }
        avg["mu_ratio_max_mean"] = max(it["mu_ratio_max_mean"] for it in items)
        avg["weight_rel_l2"] = max(it["weight_rel_l2"] for it in items)
        avg["score"] = max(avg.get("weight_rel_l2", 0.0), avg.get("rel_output_err", 0.0))
        summary[comp] = avg
    return summary


def _fake_quant_mla_pair(
    c_kv: torch.Tensor,
    k_pe: torch.Tensor | None,
    kv_cfg: KVCacheConfig,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    c_q = _fake_quant_kv_tensor(c_kv, kv_cfg, num_kv_heads=1, head_dim=int(c_kv.shape[-1]))
    k_pe_q = k_pe
    if k_pe is not None and (
        kv_cfg.strategy != "group"
        or (kv_cfg.group_size and int(k_pe.shape[-1]) % int(kv_cfg.group_size) == 0)
    ):
        k_pe_q = _fake_quant_kv_tensor(k_pe, kv_cfg, num_kv_heads=1, head_dim=int(k_pe.shape[-1]))
    return c_q, k_pe_q


def _run_unit_forward(
    unit: LayerUnit,
    weights: dict[str, torch.Tensor],
    batch: ActivationBatch,
    recipe: Recipe,
    num_kv_heads: int,
    head_dim: int,
    *,
    collect_metrics: bool,
    run_quantized: bool,
    dist_ctx: Any = None,
    tied_embed_weight: torch.Tensor | None = None,
    num_attention_heads: int | None = None,
    kv_lora_rank: int | None = None,
    qk_nope_head_dim: int | None = None,
    qk_rope_head_dim: int | None = None,
    v_head_dim: int | None = None,
    num_experts_per_tok: int = 2,
    final_norm_weight: torch.Tensor | None = None,
    fold_final_norm: bool = False,
    rope_theta: float | None = None,
    rms_norm_eps: float = 1e-6,
) -> tuple[ActivationBatch, UnitMetrics | None]:
    x_in = batch.hidden_states
    device = x_in.device
    orig_dtype = x_in.dtype

    work_weights = dict(weights)
    if unit.kind == "lm_head" and not work_weights and tied_embed_weight is not None and unit.tied_to:
        work_weights[unit.tied_to] = tied_embed_weight

    s0_online: list[dict[str, Any]] = []
    if recipe.stage0_transform is not None:
        s0_calib = x_in if x_in.is_floating_point() else None
        if unit.kind == "lm_head" and unit.tied_to is not None:
            if unit.tied_to in work_weights:
                emb_dummy = LayerUnit(index=0, name="model.embed_tokens", kind="embed")
                emb_s0 = apply_unit_rotation(
                    emb_dummy, {unit.tied_to: work_weights[unit.tied_to]}, None, recipe.stage0_transform, head_dim=head_dim
                )
                work_weights[unit.tied_to] = emb_s0.weights[unit.tied_to]
            s0_res = apply_unit_rotation(
                unit,
                work_weights,
                s0_calib,
                recipe.stage0_transform,
                head_dim=head_dim,
                final_norm_weight=final_norm_weight,
                fold_final_norm=fold_final_norm,
            )
            s0_online = s0_res.online_transforms
        else:
            s0_res = apply_unit_rotation(
                unit,
                work_weights,
                s0_calib,
                recipe.stage0_transform,
                head_dim=head_dim,
                final_norm_weight=final_norm_weight,
                fold_final_norm=fold_final_norm,
            )
            work_weights = s0_res.weights
            s0_online = s0_res.online_transforms

    primary_cfg, fp_schemes = _resolve_unit_schemes(recipe, unit, work_weights)
    online_transforms: list[dict[str, Any]] = list(s0_online)
    fused_records: list[dict[str, Any]] = []
    q_weights = work_weights
    if (collect_metrics or run_quantized) and primary_cfg.transform is not None:
        q_weights, local_online, fused_records = maybe_apply_unit_rotation(
            unit, work_weights, batch, primary_cfg.transform, head_dim=head_dim
        )
        online_transforms.extend(local_online)

    fused_input_targets = {str(r.get("target")) for r in fused_records if r.get("location") == "input"}
    fused_output_targets = {str(r.get("target")) for r in fused_records if r.get("location") == "output"}

    def _scheme_for(key: str) -> QuantScheme | None:
        if not (collect_metrics or run_quantized):
            return None
        return fp_schemes.get(key, primary_cfg.scheme)

    # Track per-linear stats
    weight_errs: list[float] = []
    weight_sqnrs: list[float] = []
    mu_acts: list[dict[str, float]] = []
    mu_ws: list[dict[str, float]] = []
    sub_records: list[tuple[str, dict[str, float]]] = []

    def _record_linear(
        comp: str,
        key: str,
        x_fp_in: torch.Tensor,
        x_q_in: torch.Tensor,
        *,
        compute_q: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_fp = work_weights[key]
        b_key = f"{key[:-len('.weight')]}.bias"
        bias = work_weights.get(b_key)
        if not compute_q:
            y_fp, _, _, _ = _linear_op(x_fp_in, w_fp, bias)
            return y_fp, y_fp, y_fp

        w_rot = q_weights.get(key, w_fp)
        b_rot = q_weights.get(b_key, bias)
        mod_name = key[: -len(".weight")]
        aliases = {mod_name, unit.name, "lm_head"} if unit.kind == "lm_head" else {mod_name}
        unfused_tied_rot = unit.tied_to is not None and key not in fused_input_targets
        sc = _scheme_for(key)
        y_q, w_q, x_mu_src, w_mu_src = _linear_op(
            x_q_in,
            w_rot,
            b_rot,
            scheme=sc,
            online_transforms=online_transforms,
            target_aliases=aliases,
            weights_ctx=q_weights,
            apply_unfused_weight_rot=unfused_tied_rot,
        )

        if not collect_metrics:
            return y_q, y_q, y_q

        y_fp, _, _, _ = _linear_op(x_fp_in, w_fp, bias)
        # Compute FP reference in the same output basis if an output rotation (e.g. R2) was applied.
        if key in fused_output_targets:
            y_fp_ref, _, _, _ = _linear_op(x_fp_in, w_rot, b_rot)
        elif _has_online_transform(aliases, "output", online_transforms):
            y_fp_ref = apply_online_transforms(y_fp, aliases, "output", q_weights, online_transforms)
        else:
            y_fp_ref = y_fp

        mu_a = compute_mu_ratio(x_mu_src)
        mu_w = compute_mu_ratio(w_mu_src)
        mu_acts.append(mu_a)
        mu_ws.append(mu_w)
        w_err = compute_weight_error(w_mu_src, w_q)
        y_err = compute_output_error(y_fp_ref, y_q)
        weight_errs.append(w_err["rel_l2"])
        weight_sqnrs.append(w_err["sqnr_db"])
        rel_out = math.sqrt(y_err["mse"]) / (float(y_fp_ref.pow(2).mean().sqrt().item()) + 1e-8)
        sub_records.append(
            (
                comp,
                {
                    "mu_ratio_max_mean": max(mu_a["mu_ratio_max_mean"], mu_w["mu_ratio_max_mean"]),
                    "mu_ratio_p999_mean": max(mu_a["mu_ratio_p999_mean"], mu_w["mu_ratio_p999_mean"]),
                    "kurtosis": max(mu_a["kurtosis"], mu_w["kurtosis"]),
                    "weight_rel_l2": w_err["rel_l2"],
                    "weight_sqnr_db": w_err["sqnr_db"],
                    "output_mse": y_err["mse"],
                    "output_cosine": y_err["cosine"],
                    "output_sqnr_db": y_err["sqnr_db"],
                    "rel_output_err": rel_out,
                },
            )
        )
        return y_fp, y_q, y_fp_ref

    y_fp_out: torch.Tensor
    y_q_out: torch.Tensor

    if unit.kind == "embed":
        emb_key = next((k for k in work_weights if k.endswith(".weight") and work_weights[k].ndim == 2), None)
        if emb_key is None:
            y_fp_out = x_in.to(torch.float32)
            y_q_out = y_fp_out
        elif x_in.is_floating_point():
            y_fp_out = x_in.to(torch.float32)
            y_q_out = y_fp_out
        else:
            w_emb = work_weights[emb_key].to(device=device, dtype=torch.float32)
            vocab = int(w_emb.shape[0])
            tokens = x_in.long()
            if (tokens < 0).any() or (tokens >= vocab).any():
                tokens = tokens.remainder(vocab)
            y_fp_out = F.embedding(tokens, w_emb)
            if (collect_metrics or run_quantized) and _has_explicit_override(recipe, unit.name, emb_key):
                w_emb_q = fake_quantize_tensor(q_weights.get(emb_key, w_emb), _scheme_for(emb_key) or primary_cfg.scheme)
                y_q_out = F.embedding(tokens, w_emb_q.to(torch.float32))
                w_err = compute_weight_error(w_emb, w_emb_q)
                weight_errs.append(w_err["rel_l2"])
                weight_sqnrs.append(w_err["sqnr_db"])
            else:
                y_q_out = y_fp_out
            mu_acts = [compute_mu_ratio(y_q_out)]

    elif unit.kind == "final_norm":
        norm_key = _find_key_ending(work_weights, ("model.norm.weight", "norm.weight", ".ln_f.weight", ".weight"))
        norm_w = work_weights.get(norm_key) if norm_key else None
        y_fp_out = _apply_rmsnorm(x_in, norm_w)
        y_q_out = y_fp_out

    elif unit.kind == "lm_head":
        lm_key = next((k for k in work_weights if k.endswith(".weight") and work_weights[k].ndim == 2), None)
        if lm_key is None:
            y_fp_out = x_in.to(torch.float32)
            y_q_out = y_fp_out
        else:
            x_f = x_in.to(torch.float32)
            y_fp_out, y_q_out, _ = _record_linear(
                "lm_head", lm_key, x_f, x_f, compute_q=(collect_metrics or run_quantized)
            )

    elif unit.kind == "decoder":
        x_f = x_in.to(torch.float32)
        in_norm_k = _find_key_ending(work_weights, ("input_layernorm.weight", ".ln_1.weight"))
        post_norm_k = _find_key_ending(work_weights, ("post_attention_layernorm.weight", ".ln_2.weight"))
        h_attn_in = _apply_rmsnorm(x_f, work_weights.get(in_norm_k) if in_norm_k else None)

        q_key = _find_key_ending(work_weights, ("self_attn.q_proj.weight",))
        q_a_key = _find_key_ending(work_weights, ("self_attn.q_a_proj.weight",))
        q_a_ln_key = _find_key_ending(work_weights, ("self_attn.q_a_layernorm.weight",))
        q_b_key = _find_key_ending(work_weights, ("self_attn.q_b_proj.weight",))
        k_key = _find_key_ending(work_weights, ("self_attn.k_proj.weight",))
        v_key = _find_key_ending(work_weights, ("self_attn.v_proj.weight",))
        o_key = _find_key_ending(work_weights, ("self_attn.o_proj.weight",))
        mla_key = _find_key_ending(work_weights, ("self_attn.kv_a_proj_with_mqa.weight",))
        kv_a_ln_key = _find_key_ending(work_weights, ("self_attn.kv_a_layernorm.weight",))
        kv_b_key = _find_key_ending(work_weights, ("self_attn.kv_b_proj.weight",))

        r3_transforms = [tr for tr in online_transforms if tr.get("location") == "post_rope_qk"]

        def _apply_r3(t: torch.Tensor) -> torch.Tensor:
            out_t = t
            for tr in r3_transforms:
                if tr.get("type") == "hadamard":
                    out_t = apply_block_hadamard(
                        out_t,
                        block_size=int(tr["block_size"]),
                        seed=tr.get("sign_seed"),
                        inverse=bool(tr.get("inverse", False)),
                    )
            return out_t

        q_norm_k = _find_key_ending(work_weights, ("self_attn.q_norm.weight", "q_norm.weight"))
        k_norm_k = _find_key_ending(work_weights, ("self_attn.k_norm.weight", "k_norm.weight"))
        q_norm_w = work_weights.get(q_norm_k) if q_norm_k else None
        k_norm_w = work_weights.get(k_norm_k) if k_norm_k else None

        do_q = collect_metrics or run_quantized
        need_fp_path = collect_metrics or not run_quantized
        if q_key and k_key and v_key and o_key:
            q_fp, q_q, _ = _record_linear("q_proj", q_key, h_attn_in, h_attn_in, compute_q=do_q)
            k_fp, k_q, _ = _record_linear("k_proj", k_key, h_attn_in, h_attn_in, compute_q=do_q)
            v_fp, v_q, v_fp_ref = _record_linear("v_proj", v_key, h_attn_in, h_attn_in, compute_q=do_q)

            if need_fp_path:
                q_fp, k_fp = apply_qk_norm_and_rope(
                    q_fp,
                    k_fp,
                    head_dim=head_dim,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_norm_eps,
                )
            if do_q:
                q_q, k_q = apply_qk_norm_and_rope(
                    q_q,
                    k_q,
                    head_dim=head_dim,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_norm_eps,
                )
            else:
                q_q, k_q = q_fp, k_fp

            q_q_attn = _apply_r3(q_q) if (do_q and r3_transforms) else q_q
            k_q_post = _apply_r3(k_q) if (do_q and r3_transforms) else k_q
            k_kv_q, v_kv_q = k_q_post, v_q
            if do_q and primary_cfg.kv_cache is not None:
                k_kv_q = _fake_quant_kv_tensor(k_q_post, primary_cfg.kv_cache, num_kv_heads, head_dim)
                v_kv_q = _fake_quant_kv_tensor(v_q, primary_cfg.kv_cache, num_kv_heads, head_dim)
            if collect_metrics:
                k_kv_ref = _apply_r3(k_fp) if r3_transforms else k_fp
                v_kv_ref = v_fp_ref
                if primary_cfg.kv_cache is not None:
                    k_iso = _fake_quant_kv_tensor(k_kv_ref, primary_cfg.kv_cache, num_kv_heads, head_dim)
                    v_iso = _fake_quant_kv_tensor(v_kv_ref, primary_cfg.kv_cache, num_kv_heads, head_dim)
                else:
                    k_iso, v_iso = k_kv_ref, v_kv_ref
                kv_err_k = compute_output_error(k_kv_ref, k_iso)
                kv_err_v = compute_output_error(v_kv_ref, v_iso)
                kv_mse = 0.5 * (kv_err_k["mse"] + kv_err_v["mse"])
                kv_cos = 0.5 * (kv_err_k["cosine"] + kv_err_v["cosine"])
                kv_sqnr = min(kv_err_k["sqnr_db"], kv_err_v["sqnr_db"])
                kv_rel = math.sqrt(kv_mse) / (float(k_kv_ref.pow(2).mean().sqrt().item()) + 1e-8)
                sub_records.append(
                    (
                        "kv_cache",
                        {
                            "mu_ratio_max_mean": max(
                                compute_mu_ratio(k_kv_ref)["mu_ratio_max_mean"],
                                compute_mu_ratio(v_kv_ref)["mu_ratio_max_mean"],
                            ),
                            "mu_ratio_p999_mean": 1.0,
                            "kurtosis": 3.0,
                            "weight_rel_l2": kv_rel if primary_cfg.kv_cache is not None else 0.0,
                            "weight_sqnr_db": kv_sqnr,
                            "output_mse": kv_mse,
                            "output_cosine": kv_cos,
                            "output_sqnr_db": kv_sqnr,
                            "rel_output_err": kv_rel if primary_cfg.kv_cache is not None else 0.0,
                        },
                    )
                )

            attn_ctx_q = _attention_sdpa(q_q_attn, k_kv_q, v_kv_q, num_kv_heads, head_dim) if do_q else None
            if need_fp_path:
                attn_ctx_fp = _attention_sdpa(q_fp, k_fp, v_fp, num_kv_heads, head_dim)
            else:
                assert attn_ctx_q is not None
                attn_ctx_fp = attn_ctx_q
            if attn_ctx_q is None:
                attn_ctx_q = attn_ctx_fp
            attn_out_fp, attn_out_q, _ = _record_linear("o_proj", o_key, attn_ctx_fp, attn_ctx_q, compute_q=do_q)
            h_post_attn_fp = x_f + attn_out_fp
            h_post_attn_q = x_f + attn_out_q
        elif mla_key and (q_a_key or q_key):
            if q_a_key:
                qa_fp, qa_q, _ = _record_linear("q_proj", q_a_key, h_attn_in, h_attn_in, compute_q=do_q)
                qa_ln = work_weights.get(q_a_ln_key) if q_a_ln_key else None
                qa_fp_n = _apply_rmsnorm(qa_fp, qa_ln) if qa_ln is not None else qa_fp
                qa_q_n = (_apply_rmsnorm(qa_q, qa_ln) if qa_ln is not None else qa_q) if do_q else qa_fp_n
                if q_b_key:
                    q_fp, q_q, _ = _record_linear("q_proj", q_b_key, qa_fp_n, qa_q_n, compute_q=do_q)
                else:
                    q_fp, q_q = qa_fp_n, qa_q_n
            else:
                assert q_key is not None
                q_fp, q_q, _ = _record_linear("q_proj", q_key, h_attn_in, h_attn_in, compute_q=do_q)

            kva_fp, kva_q, _ = _record_linear("k_proj", mla_key, h_attn_in, h_attn_in, compute_q=do_q)
            eff_rank = _infer_mla_kv_rank(
                work_weights, mla_key, kv_b_key, kv_a_ln_key, kv_lora_rank, qk_rope_head_dim
            )
            if 0 < eff_rank < int(kva_fp.shape[-1]):
                c_kv_fp_raw, k_pe_fp = kva_fp[..., :eff_rank], kva_fp[..., eff_rank:]
                c_kv_q_raw, k_pe_q = kva_q[..., :eff_rank], kva_q[..., eff_rank:]
            else:
                c_kv_fp_raw, k_pe_fp = kva_fp, None
                c_kv_q_raw, k_pe_q = kva_q, None

            kva_ln = work_weights.get(kv_a_ln_key) if kv_a_ln_key else None
            c_kv_fp = _apply_rmsnorm(c_kv_fp_raw, kva_ln) if kva_ln is not None else c_kv_fp_raw
            c_kv_q = (_apply_rmsnorm(c_kv_q_raw, kva_ln) if kva_ln is not None else c_kv_q_raw) if do_q else c_kv_fp

            if do_q and primary_cfg.kv_cache is not None:
                c_kv_q, k_pe_q = _fake_quant_mla_pair(c_kv_q, k_pe_q, primary_cfg.kv_cache)

            if collect_metrics:
                if primary_cfg.kv_cache is not None:
                    c_iso, k_pe_iso = _fake_quant_mla_pair(c_kv_fp, k_pe_fp, primary_cfg.kv_cache)
                else:
                    c_iso, k_pe_iso = c_kv_fp, k_pe_fp
                c_err = compute_output_error(c_kv_fp, c_iso)
                if k_pe_fp is not None and k_pe_iso is not None:
                    p_err = compute_output_error(k_pe_fp, k_pe_iso)
                    kv_mse = 0.5 * (c_err["mse"] + p_err["mse"])
                    kv_cos = 0.5 * (c_err["cosine"] + p_err["cosine"])
                    kv_sqnr = min(c_err["sqnr_db"], p_err["sqnr_db"])
                    mu_kv = max(
                        compute_mu_ratio(c_kv_fp)["mu_ratio_max_mean"],
                        compute_mu_ratio(k_pe_fp)["mu_ratio_max_mean"],
                    )
                else:
                    kv_mse, kv_cos, kv_sqnr = c_err["mse"], c_err["cosine"], c_err["sqnr_db"]
                    mu_kv = compute_mu_ratio(c_kv_fp)["mu_ratio_max_mean"]
                kv_rel = math.sqrt(kv_mse) / (float(c_kv_fp.pow(2).mean().sqrt().item()) + 1e-8)
                sub_records.append(
                    (
                        "kv_cache",
                        {
                            "mu_ratio_max_mean": mu_kv,
                            "mu_ratio_p999_mean": 1.0,
                            "kurtosis": 3.0,
                            "weight_rel_l2": kv_rel if primary_cfg.kv_cache is not None else 0.0,
                            "weight_sqnr_db": kv_sqnr,
                            "output_mse": kv_mse,
                            "output_cosine": kv_cos,
                            "output_sqnr_db": kv_sqnr,
                            "rel_output_err": kv_rel if primary_cfg.kv_cache is not None else 0.0,
                        },
                    )
                )

            if kv_b_key and o_key:
                kvb_fp, kvb_q, _ = _record_linear("v_proj", kv_b_key, c_kv_fp, c_kv_q, compute_q=do_q)
                o_in_dim = int(work_weights[o_key].shape[1])
                attn_ctx_q = (
                    _compute_mla_sdpa(
                        q_q,
                        kvb_q,
                        k_pe_q,
                        o_in_dim=o_in_dim,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        qk_nope_head_dim=qk_nope_head_dim,
                        qk_rope_head_dim=qk_rope_head_dim,
                        v_head_dim=v_head_dim,
                    )
                    if do_q
                    else None
                )
                if need_fp_path:
                    attn_ctx_fp = _compute_mla_sdpa(
                        q_fp,
                        kvb_fp,
                        k_pe_fp,
                        o_in_dim=o_in_dim,
                        num_attention_heads=num_attention_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        qk_nope_head_dim=qk_nope_head_dim,
                        qk_rope_head_dim=qk_rope_head_dim,
                        v_head_dim=v_head_dim,
                    )
                else:
                    attn_ctx_fp = attn_ctx_q
                if attn_ctx_q is None:
                    attn_ctx_q = attn_ctx_fp
                if attn_ctx_fp is not None and attn_ctx_q is not None:
                    attn_out_fp, attn_out_q, _ = _record_linear("o_proj", o_key, attn_ctx_fp, attn_ctx_q, compute_q=do_q)
                    h_post_attn_fp = x_f + attn_out_fp
                    h_post_attn_q = x_f + attn_out_q
                else:
                    h_post_attn_fp = x_f
                    h_post_attn_q = x_f
            elif o_key and int(q_fp.shape[-1]) == int(work_weights[o_key].shape[1]):
                attn_out_fp, attn_out_q, _ = _record_linear("o_proj", o_key, q_fp, q_q, compute_q=do_q)
                h_post_attn_fp = x_f + attn_out_fp
                h_post_attn_q = x_f + attn_out_q
            else:
                h_post_attn_fp = x_f + q_fp if q_fp.shape[-1] == x_f.shape[-1] else x_f
                h_post_attn_q = x_f + q_q if q_q.shape[-1] == x_f.shape[-1] else x_f
        else:
            h_post_attn_fp = x_f
            h_post_attn_q = x_f

        h_mlp_in_q = _apply_rmsnorm(h_post_attn_q, work_weights.get(post_norm_k) if post_norm_k else None)
        if need_fp_path:
            h_mlp_in_fp = _apply_rmsnorm(h_post_attn_fp, work_weights.get(post_norm_k) if post_norm_k else None)
        else:
            h_mlp_in_fp = h_mlp_in_q

        router_key = _find_key_ending(work_weights, (".mlp.gate.weight",))
        if unit.moe_experts:
            mlp_acc_q = torch.zeros_like(h_post_attn_q)
            mlp_acc_fp = torch.zeros_like(h_post_attn_fp) if need_fp_path else mlp_acc_q

            # Shared expert
            sh_gate_k = _find_key_ending(work_weights, ("shared_experts.gate_proj.weight", "shared_expert.gate_proj.weight"))
            sh_up_k = _find_key_ending(work_weights, ("shared_experts.up_proj.weight", "shared_expert.up_proj.weight"))
            sh_down_k = _find_key_ending(work_weights, ("shared_experts.down_proj.weight", "shared_expert.down_proj.weight"))
            if sh_gate_k and sh_up_k and sh_down_k:
                sg_fp, sg_q, _ = _record_linear("shared_expert", sh_gate_k, h_mlp_in_fp, h_mlp_in_q, compute_q=do_q)
                su_fp, su_q, _ = _record_linear("shared_expert", sh_up_k, h_mlp_in_fp, h_mlp_in_q, compute_q=do_q)
                sh_mid_q = F.silu(sg_q) * su_q
                sh_mid_fp = (F.silu(sg_fp) * su_fp) if need_fp_path else sh_mid_q
                sd_fp, sd_q, _ = _record_linear("shared_expert", sh_down_k, sh_mid_fp, sh_mid_q, compute_q=do_q)
                mlp_acc_q = mlp_acc_q + sd_q
                if need_fp_path:
                    mlp_acc_fp = mlp_acc_fp + sd_fp

            # Router + routed experts
            flat_q = h_mlp_in_q.reshape(-1, h_mlp_in_q.shape[-1])
            flat_fp = h_mlp_in_fp.reshape(-1, h_mlp_in_fp.shape[-1]) if need_fp_path else flat_q
            routed_flat_q = torch.zeros_like(flat_q)
            routed_flat_fp = torch.zeros_like(flat_fp) if need_fp_path else routed_flat_q

            if router_key:
                r_fp, r_q, _ = _record_linear("moe_router", router_key, flat_fp, flat_q, compute_q=do_q)
                probs_q = F.softmax(r_q, dim=-1)
                top_k = max(1, min(int(num_experts_per_tok), probs_q.shape[-1]))
                vals_q, idx_q = torch.topk(probs_q, k=top_k, dim=-1)
                vals_q = vals_q / vals_q.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                if need_fp_path:
                    probs_fp = F.softmax(r_fp, dim=-1)
                    vals_fp, idx_fp = torch.topk(probs_fp, k=top_k, dim=-1)
                    vals_fp = vals_fp / vals_fp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                else:
                    vals_fp, idx_fp = vals_q, idx_q
            else:
                top_k = 1
                idx_q = torch.zeros((flat_q.shape[0], 1), dtype=torch.long, device=device)
                vals_q = torch.ones((flat_q.shape[0], 1), dtype=torch.float32, device=device)
                idx_fp, vals_fp = idx_q, vals_q

            local_expert_ids = sorted(
                eid for eid in unit.moe_experts
                if f"{unit.name}.mlp.experts.{eid}.down_proj.weight" in work_weights
                or f"{unit.name}.mlp.experts.{eid}.gate_proj.weight" in work_weights
            )
            for eid in local_expert_ids:
                ek_gate = f"{unit.name}.mlp.experts.{eid}.gate_proj.weight"
                ek_up = f"{unit.name}.mlp.experts.{eid}.up_proj.weight"
                ek_down = f"{unit.name}.mlp.experts.{eid}.down_proj.weight"
                if ek_gate not in work_weights or ek_up not in work_weights or ek_down not in work_weights:
                    continue

                if need_fp_path:
                    mask_fp = idx_fp == eid
                    tok_fp = mask_fp.any(dim=-1).nonzero(as_tuple=False).reshape(-1)
                    in_e_fp = flat_fp[tok_fp] if tok_fp.numel() > 0 else flat_fp[:0]
                else:
                    mask_fp = idx_q == eid
                    tok_fp = mask_fp.any(dim=-1).nonzero(as_tuple=False).reshape(-1)
                    in_e_fp = flat_q[:0]

                if collect_metrics and not run_quantized:
                    # Keep routed token slice aligned to FP routing when probing per-expert output error.
                    mask_q, tok_q, vals_q_use = mask_fp, tok_fp, vals_fp
                    in_e_q = flat_q[tok_fp] if tok_fp.numel() > 0 else flat_q[:0]
                else:
                    mask_q = idx_q == eid
                    tok_q = mask_q.any(dim=-1).nonzero(as_tuple=False).reshape(-1)
                    vals_q_use = vals_q
                    in_e_q = flat_q[tok_q] if tok_q.numel() > 0 else flat_q[:0]

                eg_fp, eg_q, _ = _record_linear("routed_expert", ek_gate, in_e_fp, in_e_q, compute_q=do_q)
                eu_fp, eu_q, _ = _record_linear("routed_expert", ek_up, in_e_fp, in_e_q, compute_q=do_q)
                e_mid_q = F.silu(eg_q) * eu_q
                e_mid_fp = (F.silu(eg_fp) * eu_fp) if need_fp_path else e_mid_q
                ed_fp, ed_q, _ = _record_linear("routed_expert", ek_down, e_mid_fp, e_mid_q, compute_q=do_q)
                if need_fp_path and tok_fp.numel() > 0:
                    w_tok_fp = (vals_fp[tok_fp] * mask_fp[tok_fp].to(torch.float32)).sum(dim=-1, keepdim=True)
                    routed_flat_fp.index_add_(0, tok_fp, ed_fp * w_tok_fp)
                if tok_q.numel() > 0:
                    w_tok_q = (vals_q_use[tok_q] * mask_q[tok_q].to(torch.float32)).sum(dim=-1, keepdim=True)
                    routed_flat_q.index_add_(0, tok_q, ed_q * w_tok_q)

            if dist_ctx is not None and dist_ctx.is_distributed and dist_ctx.world_size > 1:
                if need_fp_path:
                    dist.all_reduce(routed_flat_fp, op=dist.ReduceOp.SUM)
                if do_q:
                    dist.all_reduce(routed_flat_q, op=dist.ReduceOp.SUM)

            mlp_acc_q = mlp_acc_q + routed_flat_q.reshape_as(h_post_attn_q)
            y_q_out = h_post_attn_q + mlp_acc_q
            if need_fp_path:
                mlp_acc_fp = mlp_acc_fp + routed_flat_fp.reshape_as(h_post_attn_fp)
                y_fp_out = h_post_attn_fp + mlp_acc_fp
            else:
                y_fp_out = y_q_out
        else:
            g_key = _find_key_ending(work_weights, ("mlp.gate_proj.weight",))
            u_key = _find_key_ending(work_weights, ("mlp.up_proj.weight",))
            d_key = _find_key_ending(work_weights, ("mlp.down_proj.weight",))
            if g_key and u_key and d_key:
                gf_fp, gf_q, _ = _record_linear("gate_proj", g_key, h_mlp_in_fp, h_mlp_in_q, compute_q=do_q)
                uf_fp, uf_q, _ = _record_linear("up_proj", u_key, h_mlp_in_fp, h_mlp_in_q, compute_q=do_q)
                d_mid_q = F.silu(gf_q) * uf_q
                d_mid_fp = (F.silu(gf_fp) * uf_fp) if need_fp_path else d_mid_q
                df_fp, df_q, _ = _record_linear("down_proj", d_key, d_mid_fp, d_mid_q, compute_q=do_q)
                y_fp_out = h_post_attn_fp + df_fp
                y_q_out = h_post_attn_q + df_q
            else:
                y_fp_out = h_post_attn_fp
                y_q_out = h_post_attn_q
    else:
        y_fp_out = x_in.to(torch.float32)
        y_q_out = y_fp_out

    if dist_ctx is not None and dist_ctx.is_distributed and dist_ctx.world_size > 1 and collect_metrics:
        local_bundle = {
            "weight_errs": weight_errs,
            "weight_sqnrs": weight_sqnrs,
            "mu_acts": mu_acts,
            "mu_ws": mu_ws,
            "sub_records": sub_records,
        }
        gathered: list[dict[str, Any] | None] = [None] * dist_ctx.world_size
        dist.all_gather_object(gathered, local_bundle)
        if unit.moe_experts:
            weight_errs = [v for part in gathered if part for v in part["weight_errs"]]
            weight_sqnrs = [v for part in gathered if part for v in part["weight_sqnrs"]]
            mu_acts = [v for part in gathered if part for v in part["mu_acts"]]
            mu_ws = [v for part in gathered if part for v in part["mu_ws"]]
            sub_records = [v for part in gathered if part for v in part["sub_records"]]

    metrics_obj: UnitMetrics | None = None
    if collect_metrics:
        out_err = compute_output_error(y_fp_out, y_q_out)
        all_mu = mu_acts + mu_ws
        if not all_mu:
            all_mu = [compute_mu_ratio(x_in)]
        mu_max_mean = max((m["mu_ratio_max_mean"] for m in all_mu), default=0.0)
        mu_p999_mean = max((m["mu_ratio_p999_mean"] for m in all_mu), default=0.0)
        kurt = max((m["kurtosis"] for m in all_mu), default=0.0)
        w_rel = max(weight_errs, default=0.0)
        w_sqnr = min(weight_sqnrs, default=100.0)
        metrics_obj = UnitMetrics(
            unit_name=unit.name,
            mu_ratio_max_mean=mu_max_mean,
            mu_ratio_p999_mean=mu_p999_mean,
            kurtosis=kurt,
            weight_rel_l2=w_rel,
            weight_sqnr_db=w_sqnr,
            output_mse=out_err["mse"],
            output_cosine=out_err["cosine"],
            output_sqnr_db=out_err["sqnr_db"],
            submodule_metrics=_summarize_submodules(sub_records),
        )

    out_hidden = (y_q_out if run_quantized else y_fp_out).to(dtype=orig_dtype if orig_dtype.is_floating_point else torch.bfloat16)
    return ActivationBatch(
        hidden_states=out_hidden,
        attention_mask=batch.attention_mask,
        position_ids=batch.position_ids,
        router_indices=batch.router_indices,
    ), metrics_obj


def _select_topk_suspects(
    unit_metrics: list[UnitMetrics],
    units_by_name: dict[str, LayerUnit],
    top_k_e2e: int,
) -> list[str]:
    if top_k_e2e <= 0:
        return []

    candidates = [
        m for m in unit_metrics
        if units_by_name[m.unit_name].kind in ("decoder", "lm_head")
    ]
    if not candidates:
        candidates = list(unit_metrics)

    decoders = [m.unit_name for m in candidates if units_by_name[m.unit_name].kind == "decoder"]
    anchors: list[str] = []
    if any(m.unit_name == "lm_head" for m in candidates):
        anchors.append("lm_head")
    if decoders:
        anchors.append(decoders[0])
        if decoders[-1] not in anchors:
            anchors.append(decoders[-1])

    def _suspect_score(m: UnitMetrics) -> float:
        return (
            m.mu_ratio_max_mean / 10.0
            + m.weight_rel_l2 * 5.0
            + max(0.0, 20.0 - m.output_sqnr_db) / 5.0
        )

    selected = anchors[:top_k_e2e]
    remaining = sorted(
        (m for m in candidates if m.unit_name not in selected),
        key=_suspect_score,
        reverse=True,
    )
    for m in remaining:
        if len(selected) >= top_k_e2e:
            break
        selected.append(m.unit_name)
    return selected


def _build_component_matrix(unit_metrics: list[UnitMetrics]) -> dict[str, dict[str, float]]:
    matrix: dict[str, dict[str, float]] = {comp: {} for comp in _CANONICAL_COMPONENTS}
    for m in unit_metrics:
        for comp, stats in m.submodule_metrics.items():
            matrix.setdefault(comp, {})[m.unit_name] = float(
                stats.get("score", stats.get("weight_rel_l2", 0.0))
            )
    return {comp: row for comp, row in matrix.items() if row or comp in _CANONICAL_COMPONENTS}


def run_sensitivity_diagnosis(
    engine: LayerStreamingEngine,
    loader: LazyShardLoader | None,
    base_recipe: Recipe,
    calib_tokens: torch.Tensor,
    top_k_e2e: int = 8,
) -> DiagnosticReport:
    """Phase 1 forward-only sensitivity diagnosis: 1-pass streaming metrics + Top-K exact leave-one-in KL/PPL."""
    topo = engine.topology
    units_by_name = {u.name: u for u in topo.units}
    num_kv_heads = topo.num_kv_heads
    head_dim = topo.head_dim

    for unit in topo.units:
        engine.cache.evict(unit.name)

    tied_cache: dict[str, torch.Tensor] = {}
    final_norm_cache: dict[str, torch.Tensor] = {}

    def _resolve_tied(unit: LayerUnit, device: torch.device) -> torch.Tensor | None:
        if not unit.tied_to:
            return None
        cached = tied_cache.get(unit.tied_to)
        if cached is not None:
            return cached.to(device)
        if loader is not None:
            embed_unit = next((u for u in topo.units if u.kind == "embed"), None)
            if embed_unit is not None:
                emb_weights = loader.load_unit_tensors(embed_unit, decode=True, device=device)
                for k, v in emb_weights.items():
                    if k.endswith(".weight"):
                        tied_cache[k] = v.detach().cpu()
                if unit.tied_to in tied_cache:
                    return tied_cache[unit.tied_to].to(device)
        return None

    def _resolve_final_norm(device: torch.device) -> torch.Tensor | None:
        if final_norm_cache:
            return next(iter(final_norm_cache.values())).to(device)
        if loader is not None:
            fn_unit = next((u for u in topo.units if u.kind == "final_norm"), None)
            if fn_unit is not None:
                fn_weights = loader.load_unit_tensors(fn_unit, decode=True, device=device)
                for k, v in fn_weights.items():
                    if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                        final_norm_cache[k] = v.detach().cpu()
                        return v.to(device)
        return None

    lm_head_unit = next((u for u in topo.units if u.kind == "lm_head"), None)
    if (
        engine.forward_mode == "pp"
        and engine.dist_ctx.is_distributed
        and engine.dist_ctx.world_size > 1
        and engine.transport.mode == "rank0_scatter_gather"
        and lm_head_unit is not None
    ):
        all_names = [u.name for u in topo.units]
        owner_r = next(
            (
                r
                for r in range(engine.dist_ctx.world_size)
                if lm_head_unit.name in partition_layers(all_names, engine.dist_ctx.world_size, r)
            ),
            None,
        )
        if owner_r is not None and owner_r != 0:
            if lm_head_unit.tied_to is not None:
                if engine.dist_ctx.rank == 0:
                    tw = _resolve_tied(lm_head_unit, engine.dist_ctx.device)
                    _send_tensor_dict(
                        {lm_head_unit.tied_to: tw} if tw is not None else {},
                        dst=owner_r,
                        device=engine.dist_ctx.device,
                    )
                elif engine.dist_ctx.rank == owner_r:
                    recvd = _recv_tensor_dict(src=0, device=engine.dist_ctx.device)
                    for k, v in recvd.items():
                        tied_cache[k] = v.detach().cpu()
            if base_recipe.stage0_transform is not None and not topo.tie_word_embeddings:
                if engine.dist_ctx.rank == 0:
                    fnw = _resolve_final_norm(engine.dist_ctx.device)
                    _send_tensor_dict(
                        {"final_norm": fnw} if fnw is not None else {},
                        dst=owner_r,
                        device=engine.dist_ctx.device,
                    )
                elif engine.dist_ctx.rank == owner_r:
                    recvd = _recv_tensor_dict(src=0, device=engine.dist_ctx.device)
                    for k, v in recvd.items():
                        final_norm_cache[k] = v.detach().cpu()

    has_tied_lm_head = any(u.kind == "lm_head" and u.tied_to is not None for u in topo.units)
    topo_fwd_kwargs = {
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

    def _stage1a_fn(
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        batch: ActivationBatch,
    ) -> tuple[ActivationBatch, tuple[UnitMetrics, torch.Tensor | None]]:
        if unit.kind == "embed":
            for k, v in weights.items():
                if k.endswith(".weight"):
                    tied_cache[k] = v.detach().cpu()
        elif unit.kind == "final_norm":
            for k, v in weights.items():
                if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight", ".weight")):
                    final_norm_cache[k] = v.detach().cpu()
        tied_w = _resolve_tied(unit, batch.hidden_states.device)
        fn_w = _resolve_final_norm(batch.hidden_states.device) if (unit.kind == "lm_head" and base_recipe.stage0_transform is not None) else None
        with torch.no_grad():
            out_batch, metrics = _run_unit_forward(
                unit,
                weights,
                batch,
                base_recipe,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                collect_metrics=True,
                run_quantized=False,
                dist_ctx=(engine.dist_ctx if engine.forward_mode == "layer_stream" else None),
                tied_embed_weight=tied_w,
                final_norm_weight=fn_w,
                **topo_fwd_kwargs,
            )
        logits = out_batch.hidden_states.detach().cpu() if unit.kind == "lm_head" else None
        assert metrics is not None
        return out_batch, (metrics, logits)

    stage1a_raw = engine.run_streaming_pass(
        loader=loader,
        calib_tokens=calib_tokens,
        unit_fn=_stage1a_fn,
        error_propagation=True,
        prefetch=True,
    )

    unit_metrics: list[UnitMetrics] = []
    logits_fp: torch.Tensor | None = None
    for unit in topo.units:
        if unit.name not in stage1a_raw:
            continue
        m_obj, maybe_logits = stage1a_raw[unit.name]
        unit_metrics.append(m_obj)
        if maybe_logits is not None:
            logits_fp = maybe_logits

    topk_e2e: dict[str, dict[str, float]] = {}
    suspect_names = _select_topk_suspects(unit_metrics, units_by_name, top_k_e2e)

    if logits_fp is not None and suspect_names:
        tokens_ref = calib_tokens.unsqueeze(0) if calib_tokens.ndim == 1 else calib_tokens
        if logits_fp.ndim == 3 and tokens_ref.ndim == 2 and logits_fp.shape[1] > 1:
            logits_fp_eval = logits_fp[:, :-1, :]
            target_eval = tokens_ref[:, 1:]
        else:
            logits_fp_eval = logits_fp
            target_eval = tokens_ref

        unit_idx_map = {u.name: idx for idx, u in enumerate(topo.units)}
        can_replay_in_worker = (
            not engine.dist_ctx.is_distributed
            or engine.dist_ctx.world_size == 1
            or engine.transport.mode == "shared_posix"
        )

        def _replay_tail(
            start_idx: int,
            curr_batch: ActivationBatch,
            fetch_fn: Any,
        ) -> dict[str, float]:
            device = curr_batch.hidden_states.device
            for nxt in topo.units[start_idx + 1 :]:
                nxt_weights = fetch_fn(nxt)
                nxt_tied = _resolve_tied(nxt, device)
                nxt_fn = _resolve_final_norm(device) if (nxt.kind == "lm_head" and base_recipe.stage0_transform is not None) else None
                with torch.no_grad():
                    curr_batch, _ = _run_unit_forward(
                        nxt,
                        nxt_weights,
                        curr_batch,
                        base_recipe,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        collect_metrics=False,
                        run_quantized=False,
                        tied_embed_weight=nxt_tied,
                        final_norm_weight=nxt_fn,
                        **topo_fwd_kwargs,
                    )
                nxt_weights.clear()
            logits_q = curr_batch.hidden_states.detach().cpu()
            logits_q_eval = logits_q[:, :-1, :] if (logits_q.ndim == 3 and logits_q.shape[1] > 1) else logits_q
            return compute_kl_and_ppl(logits_fp_eval, logits_q_eval, target_eval)

        if can_replay_in_worker:
            def _replay_worker(
                unit: LayerUnit,
                weights: dict[str, torch.Tensor],
                cached_batch: ActivationBatch,
            ) -> dict[str, float]:
                device = cached_batch.hidden_states.device
                tied_w = _resolve_tied(unit, device)
                fn_w = _resolve_final_norm(device) if (unit.kind == "lm_head" and base_recipe.stage0_transform is not None) else None
                with torch.no_grad():
                    curr_batch, _ = _run_unit_forward(
                        unit,
                        weights,
                        cached_batch,
                        base_recipe,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        collect_metrics=False,
                        run_quantized=True,
                        tied_embed_weight=tied_w,
                        final_norm_weight=fn_w,
                        **topo_fwd_kwargs,
                    )
                weights.clear()
                del tied_w, fn_w
                return _replay_tail(
                    unit_idx_map[unit.name],
                    curr_batch,
                    lambda u: loader.load_unit_tensors(u, decode=True, device=device) if loader is not None else {},
                )

            topk_e2e = engine.run_layer_parallel(loader, suspect_names, _replay_worker, prefetch=True)
        else:
            if (
                engine.dist_ctx.is_distributed
                and engine.dist_ctx.world_size > 1
                and lm_head_unit is not None
            ):
                need_tied = lm_head_unit.tied_to is not None
                need_fn = base_recipe.stage0_transform is not None and not topo.tie_word_embeddings
                if need_tied or need_fn:
                    for r in range(1, engine.dist_ctx.world_size):
                        if engine.dist_ctx.rank == 0:
                            payload: dict[str, torch.Tensor] = {}
                            if need_tied and lm_head_unit.tied_to is not None:
                                tw = _resolve_tied(lm_head_unit, engine.dist_ctx.device)
                                if tw is not None:
                                    payload[f"__tied__::{lm_head_unit.tied_to}"] = tw
                            if need_fn:
                                fnw = _resolve_final_norm(engine.dist_ctx.device)
                                if fnw is not None:
                                    payload["__norm__::final_norm"] = fnw
                            _send_tensor_dict(payload, dst=r, device=engine.dist_ctx.device)
                        elif engine.dist_ctx.rank == r:
                            recvd = _recv_tensor_dict(src=0, device=engine.dist_ctx.device)
                            for k, v in recvd.items():
                                if k.startswith("__tied__::"):
                                    tied_cache.setdefault(k[len("__tied__::") :], v.detach().cpu())
                                elif k.startswith("__norm__::"):
                                    final_norm_cache.setdefault(k[len("__norm__::") :], v.detach().cpu())

            def _quant_step_worker(
                unit: LayerUnit,
                weights: dict[str, torch.Tensor],
                cached_batch: ActivationBatch,
            ) -> torch.Tensor:
                device = cached_batch.hidden_states.device
                tied_w = _resolve_tied(unit, device)
                fn_w = _resolve_final_norm(device) if (unit.kind == "lm_head" and base_recipe.stage0_transform is not None) else None
                with torch.no_grad():
                    out_b, _ = _run_unit_forward(
                        unit,
                        weights,
                        cached_batch,
                        base_recipe,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        collect_metrics=False,
                        run_quantized=True,
                        tied_embed_weight=tied_w,
                        final_norm_weight=fn_w,
                        **topo_fwd_kwargs,
                    )
                return out_b.hidden_states.detach().cpu()

            quant_hidden_map = engine.run_layer_parallel(loader, suspect_names, _quant_step_worker, prefetch=True)
            for sname in suspect_names:
                init_batch = ActivationBatch(hidden_states=quant_hidden_map[sname].to(engine.dist_ctx.device))
                topk_e2e[sname] = _replay_tail(
                    unit_idx_map[sname],
                    init_batch,
                    lambda u: engine.transport.fetch_unit_weights(loader, u, assigned_experts=None, decode=True),
                )

        for m in unit_metrics:
            if m.unit_name in topk_e2e:
                m.e2e_kl_div = float(topk_e2e[m.unit_name]["kl_div"])
                m.e2e_ppl_delta = float(topk_e2e[m.unit_name]["ppl_delta"])

    return DiagnosticReport(
        unit_metrics=unit_metrics,
        component_matrix=_build_component_matrix(unit_metrics),
        topk_e2e=topk_e2e,
        metadata={
            "model_path": base_recipe.model_path,
            "num_layers": topo.num_layers,
            "top_k_e2e": top_k_e2e,
        },
    )
