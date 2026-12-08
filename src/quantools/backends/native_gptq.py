from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from quantools.backends.native_rtn import (
    _extract_primary_unit_cfg,
    build_config_groups,
    calibrate_activation_scale,
    compute_module_calibration_input,
    extract_expert_id,
    handle_ignored_or_aux_tensor,
    maybe_apply_unit_rotation,
    maybe_calibrate_kv_cache,
    quantize_weight_rtn,
    resolve_module_cfg,
    slice_expert_activations,
)
from quantools.schema.recipe import QuantScheme, ResolvedModuleConfig
from quantools.schema.types import ActivationBatch, DistContext, LayerUnit, QuantizedUnitResult


def _find_mse_optimal_channel_scale(
    w_f32: torch.Tensor,
    h_diag: torch.Tensor,
    qmax: float,
    *,
    min_shrink: float = 0.75,
    grid_steps: int = 21,
    row_chunk: int = 16384,
) -> torch.Tensor:
    """Find per-channel symmetric scale minimizing activation-weighted output MSE tr((W-Q) diag(H) (W-Q)^T)."""
    out_f = int(w_f32.shape[0])
    s_max = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
    if grid_steps <= 1:
        return s_max

    ratios = torch.linspace(min_shrink, 1.0, steps=grid_steps, device=w_f32.device, dtype=torch.float32)
    h_w = h_diag.to(device=w_f32.device, dtype=torch.float32).unsqueeze(0)  # [1, in_f]
    best_scales = torch.empty_like(s_max)

    for r0 in range(0, out_f, row_chunk):
        r1 = min(out_f, r0 + row_chunk)
        wc = w_f32[r0:r1]
        sc_max = s_max[r0:r1]
        best_err = torch.full((r1 - r0,), float("inf"), device=w_f32.device, dtype=torch.float32)
        best_s = sc_max.clone()
        for r in ratios:
            s_cand = (sc_max * r).clamp(min=1e-12)
            q_cand = torch.round(wc / s_cand).clamp(-qmax, qmax)
            diff = wc - q_cand * s_cand
            err = (diff * diff * h_w).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better.unsqueeze(1), s_cand, best_s)
        best_scales[r0:r1] = best_s
    return best_scales


def gptq_quantize_channel_symmetric_int(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    bits: int,
    *,
    dampening_frac: float = 0.01,
    block_size: int = 128,
    actorder: bool = True,
    mse_clip: bool = True,
    mse_min_shrink: float = 0.75,
    mse_grid_steps: int = 21,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hessian-aware GPTQ + optional activation-weighted MSE scale search for per-channel symmetric INT."""
    qmax = float((1 << (bits - 1)) - 1)
    work_dev = hessian.device
    w = weight.to(device=work_dev, dtype=torch.float32).clone()
    out_f, in_f = int(w.shape[0]), int(w.shape[1])

    H = hessian.to(device=work_dev, dtype=torch.float32).clone()
    diag = torch.diagonal(H)
    dead = diag <= 0.0
    if bool(dead.any()):
        H[dead, dead] = 1.0
        w[:, dead] = 0.0
        diag = torch.diagonal(H)

    mean_diag = float(diag.mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 0.0:
        mean_diag = 1.0
    damp = max(dampening_frac * mean_diag, 1e-6)
    H.diagonal().add_(damp)

    if mse_clip:
        scale = _find_mse_optimal_channel_scale(
            w,
            torch.diagonal(H),
            qmax,
            min_shrink=mse_min_shrink,
            grid_steps=mse_grid_steps,
        )
    else:
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax

    if actorder:
        perm = torch.argsort(torch.diagonal(H), descending=True)
        invperm = torch.argsort(perm)
        w = w[:, perm]
        H = H[perm][:, perm]
    else:
        invperm = None

    # Robust Cholesky inversion (escalate dampening if nearly singular)
    h_inv_upper: torch.Tensor | None = None
    cur_damp = damp
    for _ in range(5):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            h_inv_upper = torch.linalg.cholesky(H_inv, upper=True)
            break
        except RuntimeError:
            cur_damp *= 10.0
            H.diagonal().add_(cur_damp)

    if h_inv_upper is None:
        # Degenerate Hessian fallback: keep activation-weighted MSE scale with RTN rounding
        w_orig = weight.to(device=work_dev, dtype=torch.float32)
        q_int = torch.round(w_orig / scale).clamp(-qmax, qmax).to(torch.int8)
        return q_int.to(device=weight.device), scale.squeeze(1).to(device=weight.device, dtype=torch.float32)

    q_perm = torch.empty((out_f, in_f), device=work_dev, dtype=torch.int8)
    s_vec = scale.squeeze(1)  # [out_f]

    for i1 in range(0, in_f, block_size):
        i2 = min(in_f, i1 + block_size)
        count = i2 - i1
        w_blk = w[:, i1:i2].clone()
        h_blk = h_inv_upper[i1:i2, i1:i2]
        err_blk = torch.zeros_like(w_blk)

        d_blk = torch.diagonal(h_blk).clamp(min=1e-12)
        for j in range(count):
            w_col = w_blk[:, j]
            q_col = torch.round(w_col / s_vec).clamp(-qmax, qmax)
            q_perm[:, i1 + j] = q_col.to(torch.int8)
            err = (w_col - q_col * s_vec) / d_blk[j]
            err_blk[:, j] = err
            if j + 1 < count:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * h_blk[j, j + 1 :].unsqueeze(0)

        if i2 < in_f:
            w[:, i2:] -= err_blk @ h_inv_upper[i1:i2, i2:]

    q_final = q_perm[:, invperm] if invperm is not None else q_perm
    return q_final.to(device=weight.device), s_vec.to(device=weight.device, dtype=torch.float32)


class NativeGPTQBackend:
    """Pure PyTorch GPU-accelerated Hessian GPTQ + activation-weighted MSE scale backend."""

    name: str = "native_gptq"

    def quantize_unit(
        self,
        unit: LayerUnit,
        weights: dict[str, torch.Tensor],
        calib_inputs: ActivationBatch | None,
        unit_cfg: ResolvedModuleConfig | Mapping[str, ResolvedModuleConfig],
        dist_ctx: DistContext | None = None,
        **kwargs: Any,
    ) -> QuantizedUnitResult:
        del dist_ctx
        primary_cfg = _extract_primary_unit_cfg(unit_cfg, unit.name)
        head_dim: int | None = kwargs.get("head_dim")
        num_kv_heads: int | None = kwargs.get("num_kv_heads")
        is_mla: bool = bool(kwargs.get("is_mla", False))

        work_weights, online_transforms, fused_records = maybe_apply_unit_rotation(
            unit, weights, calib_inputs, primary_cfg.transform, head_dim=head_dim
        )
        unit_weights = kwargs.get("unit_weights") or work_weights
        eff_online = online_transforms or list(kwargs.get("unit_online_transforms") or ())

        out_tensors: dict[str, torch.Tensor] = {}
        module_configs: list[tuple[str, ResolvedModuleConfig]] = []
        warnings: list[str] = []
        warned_dead_experts: set[int] = set()
        resolved_ignore_mode: str | None = None

        # Identify linear weight keys that will be quantized
        active_keys: list[tuple[str, torch.Tensor, ResolvedModuleConfig]] = []
        for key, tensor in work_weights.items():
            cfg = resolve_module_cfg(unit_cfg, key, unit.name) if (key.endswith(".weight") and tensor.ndim == 2) else None
            if cfg is not None and cfg.scheme.ignore and resolved_ignore_mode is None:
                resolved_ignore_mode = cfg.ignore_mode
            if handle_ignored_or_aux_tensor(key, tensor, cfg, out_tensors, module_configs):
                continue
            assert cfg is not None
            active_keys.append((key, tensor, cfg))

        # Stream-accumulate per-module Hessians H = (2 / N) * X^T X in mini-batches so 128x512 fits in <400MB VRAM
        hessians: dict[str, torch.Tensor] = {}
        nsamples: dict[str, int] = {}
        compute_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        if calib_inputs is not None and calib_inputs.hidden_states.numel() > 0 and active_keys:
            hs_all = calib_inputs.hidden_states
            seq_bs = int(primary_cfg.scheme.extra.get("hessian_batch_size", 16))
            n_seqs = int(hs_all.shape[0]) if hs_all.ndim >= 2 else 1
            unit_weights_dev = {k: v.to(device=compute_dev) for k, v in unit_weights.items()}
            for s0 in range(0, n_seqs, max(1, seq_bs)):
                s1 = min(n_seqs, s0 + max(1, seq_bs))
                hs_chunk = hs_all[s0:s1].to(device=compute_dev) if hs_all.ndim >= 2 else hs_all.to(device=compute_dev)
                chunk_ctx: dict[str, Any] = {}
                for key, tensor, _cfg in active_keys:
                    expert_id = extract_expert_id(key)
                    if expert_id is not None:
                        continue
                    act_x = compute_module_calibration_input(
                        key,
                        hs_chunk,
                        unit_weights_dev,
                        online_transforms=eff_online,
                        unit_name=unit.name,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        is_mla=is_mla,
                        num_attention_heads=kwargs.get("num_attention_heads"),
                        kv_lora_rank=kwargs.get("kv_lora_rank"),
                        qk_nope_head_dim=kwargs.get("qk_nope_head_dim"),
                        qk_rope_head_dim=kwargs.get("qk_rope_head_dim"),
                        v_head_dim=kwargs.get("v_head_dim"),
                        full_x=hs_chunk,
                        precomputed_ctx=chunk_ctx,
                    )
                    if act_x is None or act_x.numel() == 0:
                        continue
                    in_f = int(tensor.shape[1])
                    x2d = act_x.reshape(-1, act_x.shape[-1]).to(device=compute_dev, dtype=torch.float32)
                    if int(x2d.shape[1]) != in_f:
                        continue
                    h_part = x2d.T @ x2d
                    if key not in hessians:
                        hessians[key] = h_part
                        nsamples[key] = int(x2d.shape[0])
                    else:
                        hessians[key].add_(h_part)
                        nsamples[key] += int(x2d.shape[0])
                del chunk_ctx
            del unit_weights_dev
            if compute_dev.type == "cuda":
                torch.cuda.empty_cache()

        for key, tensor, cfg in active_keys:
            stem = key[: -len(".weight")]
            module_configs.append((stem, cfg))
            expert_id = extract_expert_id(key)
            _, is_dead = slice_expert_activations(calib_inputs, expert_id)
            scheme = cfg.scheme
            can_gptq = (
                key in hessians
                and nsamples.get(key, 0) > 0
                and scheme.w_type == "int"
                and scheme.w_symmetric
                and scheme.w_strategy == "channel"
                and 2 <= scheme.w_bits <= 8
            )
            if can_gptq:
                h_norm = hessians[key] * (2.0 / float(nsamples[key]))
                q_w, w_scale = gptq_quantize_channel_symmetric_int(
                    tensor,
                    h_norm,
                    scheme.w_bits,
                    dampening_frac=float(scheme.extra.get("dampening_frac", 0.01)),
                    block_size=int(scheme.extra.get("block_size", 128)),
                    actorder=bool(scheme.extra.get("actorder", True)),
                    mse_clip=bool(scheme.extra.get("mse_clip", True)),
                    mse_min_shrink=float(scheme.extra.get("mse_min_shrink", 0.75)),
                    mse_grid_steps=int(scheme.extra.get("mse_grid_steps", 21)),
                )
                out_tensors[key] = q_w
                out_tensors[f"{stem}.weight_scale"] = w_scale
                if scheme.a_bits is not None and not scheme.a_dynamic and calib_inputs is not None:
                    in_scale, in_zp = calibrate_activation_scale(calib_inputs.hidden_states, scheme)
                    out_tensors[f"{stem}.input_scale"] = in_scale
                    if in_zp is not None:
                        out_tensors[f"{stem}.input_zero_point"] = in_zp
            else:
                quantize_weight_rtn(
                    key=key,
                    weight=tensor,
                    cfg=cfg,
                    act_tensor=calib_inputs.hidden_states if calib_inputs is not None else None,
                    is_dead_expert=is_dead,
                    expert_id=expert_id,
                    unit_name=unit.name,
                    out_tensors=out_tensors,
                    warnings=warnings,
                    warned_dead_experts=warned_dead_experts,
                )

        kv_tensors, kv_scheme, kv_warnings = maybe_calibrate_kv_cache(
            unit,
            work_weights,
            calib_inputs,
            primary_cfg.kv_cache,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            is_mla=is_mla,
            kv_lora_rank=kwargs.get("kv_lora_rank"),
            qk_rope_head_dim=kwargs.get("qk_rope_head_dim"),
        )
        out_tensors.update(kv_tensors)
        warnings.extend(kv_warnings)

        return QuantizedUnitResult(
            unit_name=unit.name,
            tensors=out_tensors,
            config_groups=build_config_groups(unit.name, module_configs, self.name),
            kv_scheme=kv_scheme,
            online_transforms=online_transforms,
            fused_records=fused_records,
            warnings=warnings,
            ignore_mode=resolved_ignore_mode,
        )
