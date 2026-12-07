from __future__ import annotations

from collections.abc import Mapping
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from quantools.schema.recipe import TransformConfig
from quantools.schema.types import LayerUnit

_ATTN_RESIDUAL_INPUT_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_a_proj.weight",
    "kv_a_proj_with_mqa.weight",
)
_MLP_RESIDUAL_INPUT_SUFFIXES = (
    "gate_proj.weight",
    "up_proj.weight",
    "mlp.gate.weight",
)
_RESIDUAL_OUTPUT_SUFFIXES = (
    "o_proj.weight",
    "down_proj.weight",
)


@dataclass
class RotationResult:
    weights: dict[str, torch.Tensor]
    online_transforms: list[dict[str, Any]] = field(default_factory=list)
    fused_records: list[dict[str, Any]] = field(default_factory=list)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_block_size(block_size: int, dim: int | None = None) -> int:
    if not _is_power_of_two(block_size):
        raise ValueError(f"Rotation block_size ({block_size}) must be a positive power of 2")
    if dim is not None and dim % block_size != 0:
        raise ValueError(f"Feature dimension dim={dim} is not divisible by block_size={block_size}")
    return block_size


def _resolve_block_size(cfg_block_size: int | None, dim: int) -> int:
    if dim <= 0:
        raise ValueError(f"Feature dimension dim={dim} must be positive")
    if cfg_block_size is not None:
        return _validate_block_size(cfg_block_size, dim)
    largest_pow2_factor = dim & -dim
    return min(largest_pow2_factor, 128)


def _resolve_head_block_size(
    cfg_block_size: int | None,
    head_dim: int | None,
    fallback_dim: int,
) -> int:
    if head_dim is not None:
        if head_dim <= 0:
            raise ValueError(f"head_dim ({head_dim}) must be positive")
        if cfg_block_size is not None:
            _validate_block_size(cfg_block_size)
            if cfg_block_size > head_dim or head_dim % cfg_block_size != 0:
                raise ValueError(
                    f"Attention head_dim={head_dim} must be >= and divisible by block_size={cfg_block_size}"
                )
            _validate_block_size(cfg_block_size, fallback_dim)
            return cfg_block_size
        bs = head_dim & -head_dim
        _validate_block_size(bs, fallback_dim)
        return bs
    return _resolve_block_size(cfg_block_size, fallback_dim)


def hadamard_matrix(
    n: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    seed: int | None = None,
) -> torch.Tensor:
    """Construct an orthonormal n x n Sylvester Hadamard matrix with optional seeded sign flip."""
    _validate_block_size(n)
    target_device = torch.device("cpu") if device is None else torch.device(device)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32

    h = torch.ones((1, 1), device=target_device, dtype=work_dtype)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    while h.shape[0] < n:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0) * inv_sqrt2

    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (n,), generator=gen, dtype=torch.int64) * 2 - 1
        h = signs.to(device=target_device, dtype=work_dtype).unsqueeze(1) * h

    return h.to(dtype=dtype)


def _apply_block_matrix(
    tensor: torch.Tensor,
    block_size: int,
    seed: int | None,
    dim: int,
    transpose: bool = False,
) -> torch.Tensor:
    work_dtype = torch.float64 if tensor.dtype == torch.float64 else torch.float32
    h = hadamard_matrix(block_size, device=tensor.device, dtype=work_dtype, seed=seed)
    if dim == tensor.ndim - 1 or dim == -1:
        feat = tensor.shape[-1]
        _validate_block_size(block_size, feat)
        blocks = tensor.to(work_dtype).reshape(*tensor.shape[:-1], feat // block_size, block_size)
        mat = h.T if transpose else h
        return torch.matmul(blocks, mat).reshape(tensor.shape).to(dtype=tensor.dtype)
    if dim == 0 and tensor.ndim == 2:
        rows, cols = tensor.shape
        _validate_block_size(block_size, rows)
        blocks = tensor.to(work_dtype).reshape(rows // block_size, block_size, cols)
        mat = h.T if transpose else h
        return torch.matmul(mat, blocks).reshape(tensor.shape).to(dtype=tensor.dtype)
    raise ValueError(f"Unsupported rotation axis dim={dim} for shape={tuple(tensor.shape)}")


def apply_block_hadamard(
    x: torch.Tensor,
    block_size: int,
    seed: int | None = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply block-diagonal orthonormal Hadamard transform (or its transpose when inverse=True) along last dim."""
    if x.ndim < 1:
        raise ValueError(f"Expected tensor with at least 1 dimension, got shape {tuple(x.shape)}")
    return _apply_block_matrix(x, block_size=block_size, seed=seed, dim=-1, transpose=inverse)


def apply_online_transforms(
    x: torch.Tensor,
    targets: set[str],
    location: str,
    weights: Mapping[str, torch.Tensor],
    online_transforms: list[dict[str, Any]],
) -> torch.Tensor:
    """Apply matching online Hadamard or orthogonal transforms to an activation/weight tensor."""
    out = x
    orig_dtype = x.dtype
    for tr in online_transforms:
        if tr.get("target") not in targets or tr.get("location") != location:
            continue
        ttype = tr.get("type")
        if ttype == "hadamard":
            out = apply_block_hadamard(
                out,
                block_size=int(tr["block_size"]),
                seed=tr.get("sign_seed"),
                inverse=bool(tr.get("inverse", False)),
            )
        elif ttype == "orthogonal":
            w_key = tr.get("weight_key")
            if w_key and w_key in weights:
                r_mat = weights[w_key].to(device=out.device, dtype=torch.float32)
                if tr.get("inverse", False):
                    r_mat = r_mat.T
                out = (out.to(torch.float32) @ r_mat).to(
                    dtype=orig_dtype if orig_dtype.is_floating_point else torch.float32
                )
    return out


def _ste_sym_fake_quant(z: torch.Tensor, qmax: float) -> torch.Tensor:
    # Keep scale attached to the autograd graph so STE pushes Cayley rotations to shrink outlier peaks.
    scale = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    u = z / scale
    u_q = u + (u.round().clamp(-qmax, qmax) - u).detach()
    return u_q * scale


def optimize_block_spinquant(
    weight: torch.Tensor,
    calib_x: torch.Tensor,
    block_size: int,
    bits: int = 4,
    steps: int = 50,
    lr: float = 1e-2,
) -> torch.Tensor:
    """Optimize a block-diagonal orthogonal matrix via Cayley-SGD to minimize fake-quant output MSE."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got shape {tuple(weight.shape)}")
    if calib_x.ndim < 2 or calib_x.shape[-1] != weight.shape[1]:
        raise ValueError(
            f"calib_x last dim ({calib_x.shape[-1] if calib_x.ndim >= 1 else None}) "
            f"must match weight in_features ({weight.shape[1]})"
        )
    if bits < 2:
        raise ValueError(f"bits must be >= 2, got {bits}")

    in_features = weight.shape[1]
    _validate_block_size(block_size, in_features)
    num_blocks = in_features // block_size
    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32

    w_f = weight.detach().to(dtype=work_dtype)
    x_f = calib_x.detach().to(device=w_f.device, dtype=work_dtype).reshape(-1, in_features)
    qmax = float((1 << (bits - 1)) - 1)
    y_fp = x_f @ w_f.T
    y_norm = y_fp.pow(2).mean().clamp(min=1e-12)

    x_blk = x_f.reshape(-1, num_blocks, block_size)
    w_blk = w_f.reshape(-1, num_blocks, block_size)

    h0 = hadamard_matrix(block_size, device=w_f.device, dtype=work_dtype)
    r_blocks = h0.unsqueeze(0).repeat(num_blocks, 1, 1).contiguous()
    eye = torch.eye(block_size, device=w_f.device, dtype=work_dtype).unsqueeze(0)

    def _eval_loss(blocks: torch.Tensor) -> torch.Tensor:
        x_rot = torch.einsum("nbk,bkj->nbj", x_blk, blocks).reshape(-1, in_features)
        w_rot = torch.einsum("obk,bkj->obj", w_blk, blocks).reshape(-1, in_features)
        y_q = _ste_sym_fake_quant(x_rot, qmax) @ _ste_sym_fake_quant(w_rot, qmax).T
        return (y_q - y_fp).pow(2).mean() / y_norm

    with torch.no_grad():
        best_loss = float(_eval_loss(r_blocks).item())
        best_blocks = r_blocks.clone()

    for _ in range(steps):
        r_var = r_blocks.detach().requires_grad_(True)
        loss = _eval_loss(r_var)
        loss_val = float(loss.item())
        if loss_val < best_loss:
            best_loss = loss_val
            best_blocks = r_var.detach().clone()

        grad = torch.autograd.grad(loss, r_var)[0]
        skew = grad @ r_var.detach().transpose(-1, -2) - r_var.detach() @ grad.transpose(-1, -2)
        skew = 0.5 * (skew - skew.transpose(-1, -2))
        lhs = eye - 0.5 * lr * skew
        rhs = (eye + 0.5 * lr * skew) @ r_var.detach()
        r_blocks = torch.linalg.solve(lhs, rhs).detach()

    with torch.no_grad():
        final_loss = float(_eval_loss(r_blocks).item())
        if final_loss < best_loss:
            best_blocks = r_blocks.clone()

    return torch.block_diag(*best_blocks.unbind(0))


def _resolve_seed(cfg: TransformConfig) -> int | None:
    if cfg.method == "quarot":
        return 0 if cfg.seed is None else cfg.seed
    return cfg.seed


def _infer_feature_dim(
    weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
) -> int:
    if calib_inputs is not None and calib_inputs.ndim >= 1:
        return int(calib_inputs.shape[-1])
    for w in weights.values():
        if w.ndim == 2:
            return int(w.shape[1])
    for w in weights.values():
        if w.ndim == 1:
            return int(w.shape[0])
    if cfg.block_size is not None:
        return cfg.block_size
    raise ValueError("Cannot infer feature dimension from empty weights and calib_inputs=None")


def _fold_rmsnorm_into_weight(w: torch.Tensor, norm_weight: torch.Tensor | None) -> torch.Tensor:
    if norm_weight is None:
        return w
    return (w.to(torch.float32) * norm_weight.to(device=w.device, dtype=torch.float32).unsqueeze(0)).to(
        dtype=w.dtype
    )


def _apply_tied_unit_rotation(
    unit: LayerUnit,
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
) -> RotationResult:
    assert unit.tied_to is not None
    if cfg.mode == "offline_only":
        raise ValueError(
            f"Refusing destructive offline_only rotation on tied unit {unit.name!r} "
            f"(tied_to={unit.tied_to!r}); use online_only or auto_fuse_or_online"
        )

    tied_w = out_weights.get(unit.tied_to)
    dim = int(tied_w.shape[-1]) if tied_w is not None else _infer_feature_dim(out_weights, calib_inputs, cfg)
    bs = _resolve_block_size(cfg.block_size, dim)
    if calib_inputs is not None:
        _validate_block_size(bs, int(calib_inputs.shape[-1]))

    if cfg.method == "spinquant" and tied_w is not None and tied_w.ndim == 2 and calib_inputs is not None:
        r_mat = optimize_block_spinquant(tied_w, calib_inputs, bs, steps=cfg.steps, lr=cfg.lr)
        rot_key = f"{unit.name}.input_rotation"
        out_weights[rot_key] = r_mat
        online_entry: dict[str, Any] = {
            "target": unit.name,
            "location": "input",
            "type": "orthogonal",
            "weight_key": rot_key,
            "scope": cfg.scope,
        }
    else:
        online_entry = {
            "target": unit.name,
            "location": "input",
            "type": "hadamard",
            "block_size": bs,
            "sign_seed": _resolve_seed(cfg),
            "scope": cfg.scope,
        }
    return RotationResult(weights=out_weights, online_transforms=[online_entry], fused_records=[])


def _apply_stage0_global_rotation(
    unit: LayerUnit,
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
    *,
    final_norm_weight: torch.Tensor | None = None,
    fold_final_norm: bool = False,
) -> RotationResult:
    if cfg.mode == "online_only":
        raise ValueError(
            "Stage-0 global R1 does not support mode='online_only'; "
            "Stage-0 R1 is an offline residual-stream transform (use mode='offline_only' or 'auto_fuse_or_online')."
        )
    if cfg.method == "spinquant":
        raise ValueError(
            "Stage-0 global R1 does not support method='spinquant'; "
            "Phase 1 SpinQuant is strictly unit_local block optimization (use method='hadamard' or 'quarot')."
        )

    # Tied lm_head under Stage-0 R1 inherits E @ R1 from embed_tokens; never double-rotate or fail offline_only.
    if unit.tied_to is not None:
        if final_norm_weight is not None:
            is_unit_norm = torch.allclose(
                final_norm_weight.to(torch.float32),
                torch.ones_like(final_norm_weight, dtype=torch.float32),
                atol=1e-5,
            )
            if not is_unit_norm:
                raise ValueError(
                    "Stage-0 global R1 with non-unit final_norm weight cannot fold into tied lm_head "
                    "without mutating embed_tokens; untie lm_head or omit stage0_transform."
                )
        tied_w = out_weights.get(unit.tied_to)
        dim = int(tied_w.shape[-1]) if tied_w is not None else _infer_feature_dim(out_weights, calib_inputs, cfg)
        bs = _resolve_block_size(cfg.block_size, dim)
        if calib_inputs is not None:
            _validate_block_size(bs, int(calib_inputs.shape[-1]))
        seed = _resolve_seed(cfg)
        return RotationResult(
            weights=out_weights,
            online_transforms=[],
            fused_records=[
                {
                    "target": unit.name,
                    "location": "input",
                    "type": "hadamard",
                    "block_size": bs,
                    "sign_seed": seed,
                    "scope": "stage0_global",
                    "role": "R1",
                    "inherited_from": unit.tied_to,
                }
            ],
        )

    dim = _infer_feature_dim(out_weights, calib_inputs, cfg)
    bs = _resolve_block_size(cfg.block_size, dim)
    if calib_inputs is not None:
        _validate_block_size(bs, int(calib_inputs.shape[-1]))
    seed = _resolve_seed(cfg)

    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    if unit.kind == "embed":
        for key, w in list(out_weights.items()):
            if key.endswith(".weight") and w.ndim == 2:
                _validate_block_size(bs, int(w.shape[1]))
                out_weights[key] = _apply_block_matrix(w, bs, seed, dim=-1)
                fused.append(
                    {
                        "target": key,
                        "location": "output",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                    }
                )
    elif unit.kind == "decoder":
        in_norm_key = next(
            (k for k in out_weights if k.endswith(("input_layernorm.weight", ".ln_1.weight"))),
            None,
        )
        post_norm_key = next(
            (k for k in out_weights if k.endswith(("post_attention_layernorm.weight", ".ln_2.weight"))),
            None,
        )
        in_norm = out_weights.get(in_norm_key) if in_norm_key is not None else None
        post_norm = out_weights.get(post_norm_key) if post_norm_key is not None else None
        folded_attn = False
        folded_mlp = False

        for key, w in list(out_weights.items()):
            if w.ndim != 2:
                continue
            if key.endswith(_ATTN_RESIDUAL_INPUT_SUFFIXES):
                _validate_block_size(bs, int(w.shape[1]))
                w_folded = _fold_rmsnorm_into_weight(w, in_norm)
                out_weights[key] = _apply_block_matrix(w_folded, bs, seed, dim=-1)
                folded_attn = folded_attn or (in_norm is not None)
                fused.append(
                    {
                        "target": key,
                        "location": "input",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                        "norm_folded": in_norm is not None,
                    }
                )
            elif key.endswith(_MLP_RESIDUAL_INPUT_SUFFIXES):
                _validate_block_size(bs, int(w.shape[1]))
                w_folded = _fold_rmsnorm_into_weight(w, post_norm)
                out_weights[key] = _apply_block_matrix(w_folded, bs, seed, dim=-1)
                folded_mlp = folded_mlp or (post_norm is not None)
                fused.append(
                    {
                        "target": key,
                        "location": "input",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                        "norm_folded": post_norm is not None,
                    }
                )
            elif key.endswith(_RESIDUAL_OUTPUT_SUFFIXES):
                _validate_block_size(bs, int(w.shape[0]))
                out_weights[key] = _apply_block_matrix(w, bs, seed, dim=0, transpose=True)
                fused.append(
                    {
                        "target": key,
                        "location": "output",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                    }
                )
                bias_key = f"{key[:-len('.weight')]}.bias"
                if bias_key in out_weights and out_weights[bias_key].ndim == 1:
                    _validate_block_size(bs, int(out_weights[bias_key].shape[0]))
                    out_weights[bias_key] = _apply_block_matrix(out_weights[bias_key], bs, seed, dim=-1)
                    fused.append(
                        {
                            "target": bias_key,
                            "location": "output",
                            "type": "hadamard",
                            "block_size": bs,
                            "sign_seed": seed,
                            "scope": "stage0_global",
                            "role": "R1",
                        }
                    )

        if folded_attn and in_norm_key is not None:
            out_weights[in_norm_key] = torch.ones_like(out_weights[in_norm_key])
        if folded_mlp and post_norm_key is not None:
            out_weights[post_norm_key] = torch.ones_like(out_weights[post_norm_key])
    elif unit.kind == "final_norm":
        norm_key = next(
            (k for k in out_weights if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight"))),
            None,
        )
        lm_key = next((k for k in out_weights if k.endswith("lm_head.weight") and out_weights[k].ndim == 2), None)
        norm_w = out_weights.get(norm_key) if norm_key is not None else None
        if lm_key is not None:
            w_lm = _fold_rmsnorm_into_weight(out_weights[lm_key], norm_w)
            _validate_block_size(bs, int(w_lm.shape[1]))
            out_weights[lm_key] = _apply_block_matrix(w_lm, bs, seed, dim=-1)
            if norm_key is not None:
                out_weights[norm_key] = torch.ones_like(out_weights[norm_key])
            fused.append(
                {
                    "target": lm_key,
                    "location": "input",
                    "type": "hadamard",
                    "block_size": bs,
                    "sign_seed": seed,
                    "scope": "stage0_global",
                    "role": "R1",
                    "norm_folded": norm_w is not None,
                }
            )
        elif fold_final_norm:
            if norm_key is not None:
                out_weights[norm_key] = torch.ones_like(out_weights[norm_key])
            fused.append(
                {
                    "target": unit.name,
                    "location": "residual",
                    "type": "hadamard",
                    "block_size": bs,
                    "sign_seed": seed,
                    "scope": "stage0_global",
                    "role": "R1",
                    "norm_folded": True,
                }
            )
        else:
            is_unit_norm = norm_w is None or torch.allclose(
                norm_w.to(torch.float32), torch.ones_like(norm_w, dtype=torch.float32), atol=1e-5
            )
            record: dict[str, Any] = {
                "target": unit.name,
                "location": "residual",
                "type": "hadamard",
                "block_size": bs,
                "sign_seed": seed,
                "scope": "stage0_global",
                "role": "R1",
                "norm_folded": bool(is_unit_norm),
            }
            if not is_unit_norm:
                record["note"] = "lm_head.weight not co-present; non-unit final_norm left unfolded"
            fused.append(record)
    else:
        norm_key = next(
            (k for k in out_weights if k.endswith((".norm.weight", "norm.weight", ".ln_f.weight"))),
            None,
        )
        norm_w = out_weights.get(norm_key) if norm_key is not None else final_norm_weight
        folded_any = False
        for key, w in list(out_weights.items()):
            if key.endswith(".weight") and w.ndim == 2:
                _validate_block_size(bs, int(w.shape[1]))
                w_folded = _fold_rmsnorm_into_weight(w, norm_w)
                out_weights[key] = _apply_block_matrix(w_folded, bs, seed, dim=-1)
                folded_any = folded_any or (norm_w is not None)
                fused.append(
                    {
                        "target": key,
                        "location": "input",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                        "norm_folded": norm_w is not None,
                    }
                )
        if folded_any and norm_key is not None:
            out_weights[norm_key] = torch.ones_like(out_weights[norm_key])

    return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)


def _apply_nonfusable_input_rotation(
    key: str,
    target_name: str,
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
    fused: list[dict[str, Any]],
    online: list[dict[str, Any]],
    role: str | None = None,
) -> None:
    """Apply a non-fusable local input rotation: rotate weight W @ R and pair with online x @ R."""
    if cfg.mode == "offline_only":
        raise ValueError(
            f"Refusing offline_only for non-fusable unit_local rotation on {target_name!r}; "
            "online input rotation is required to preserve mathematical equivalence"
        )

    w = out_weights[key]
    in_features = int(w.shape[1])
    bs = _resolve_block_size(cfg.block_size, in_features)
    seed = _resolve_seed(cfg)
    extra = {"role": role} if role is not None else {}

    if cfg.method == "spinquant" and calib_inputs is not None:
        if calib_inputs.shape[-1] != in_features:
            raise ValueError(
                f"SpinQuant input rotation for {key!r} requires calib_inputs last dim == {in_features}, "
                f"got {calib_inputs.shape[-1]}"
            )
        r_mat = optimize_block_spinquant(w, calib_inputs, bs, steps=cfg.steps, lr=cfg.lr)
        out_weights[key] = (w.to(r_mat.dtype) @ r_mat).to(dtype=w.dtype)
        fused.append({"target": key, "location": "input", "type": "orthogonal", "scope": cfg.scope, **extra})
        rot_key = f"{target_name}.input_rotation"
        out_weights[rot_key] = r_mat
        online.append(
            {
                "target": target_name,
                "location": "input",
                "type": "orthogonal",
                "weight_key": rot_key,
                "scope": cfg.scope,
                **extra,
            }
        )
        return

    out_weights[key] = _apply_block_matrix(w, bs, seed, dim=-1)
    fused.append(
        {
            "target": key,
            "location": "input",
            "type": "hadamard",
            "block_size": bs,
            "sign_seed": seed,
            "scope": cfg.scope,
            **extra,
        }
    )
    online.append(
        {
            "target": target_name,
            "location": "input",
            "type": "hadamard",
            "block_size": bs,
            "sign_seed": seed,
            "scope": cfg.scope,
            **extra,
        }
    )


def _compute_down_proj_calib(
    down_key: str,
    w_down: torch.Tensor,
    weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
) -> torch.Tensor | None:
    if calib_inputs is None:
        return None
    inter_dim = int(w_down.shape[1])
    if calib_inputs.shape[-1] == inter_dim:
        return calib_inputs

    prefix = down_key[: -len("down_proj.weight")]
    gate_w = weights.get(f"{prefix}gate_proj.weight")
    up_w = weights.get(f"{prefix}up_proj.weight")
    x_flat = calib_inputs.reshape(-1, calib_inputs.shape[-1]).to(dtype=torch.float32)

    if gate_w is not None and up_w is not None and gate_w.shape[1] == x_flat.shape[-1]:
        g = x_flat @ gate_w.to(device=x_flat.device, dtype=torch.float32).T
        u = x_flat @ up_w.to(device=x_flat.device, dtype=torch.float32).T
        return (F.silu(g) * u).to(dtype=calib_inputs.dtype)
    if gate_w is not None and gate_w.shape[1] == x_flat.shape[-1]:
        return F.silu(x_flat @ gate_w.to(device=x_flat.device, dtype=torch.float32).T).to(dtype=calib_inputs.dtype)
    if up_w is not None and up_w.shape[1] == x_flat.shape[-1]:
        return F.silu(x_flat @ up_w.to(device=x_flat.device, dtype=torch.float32).T).to(dtype=calib_inputs.dtype)

    raise ValueError(
        f"SpinQuant R4 for {down_key!r} requires calib_inputs dim={inter_dim} or matching gate_proj/up_proj "
        f"weights, got calib_inputs dim={calib_inputs.shape[-1]}"
    )


def _apply_decoder_local_rotation(
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
    head_dim: int | None = None,
) -> RotationResult:
    seed = _resolve_seed(cfg)
    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    # R2: head-wise orthogonal rotation between v_proj output and o_proj input (bounded to head_dim)
    v_key = next((k for k in out_weights if k.endswith("v_proj.weight") and out_weights[k].ndim == 2), None)
    o_key = next((k for k in out_weights if k.endswith("o_proj.weight") and out_weights[k].ndim == 2), None)
    if v_key is not None and o_key is not None:
        w_v, w_o = out_weights[v_key], out_weights[o_key]
        bs_r2 = _resolve_head_block_size(cfg.block_size, head_dim, int(w_v.shape[0]))
        _validate_block_size(bs_r2, int(w_o.shape[1]))
        if cfg.mode != "online_only":
            out_weights[v_key] = _apply_block_matrix(w_v, bs_r2, seed, dim=0, transpose=True)
            out_weights[o_key] = _apply_block_matrix(w_o, bs_r2, seed, dim=-1)
            for tkey, loc in ((v_key, "output"), (o_key, "input")):
                fused.append(
                    {
                        "target": tkey,
                        "location": loc,
                        "type": "hadamard",
                        "block_size": bs_r2,
                        "sign_seed": seed,
                        "scope": "unit_local",
                        "role": "R2",
                    }
                )
            v_bias_key = f"{v_key[:-len('.weight')]}.bias"
            if v_bias_key in out_weights and out_weights[v_bias_key].ndim == 1:
                _validate_block_size(bs_r2, int(out_weights[v_bias_key].shape[0]))
                out_weights[v_bias_key] = _apply_block_matrix(out_weights[v_bias_key], bs_r2, seed, dim=-1)
                fused.append(
                    {
                        "target": v_bias_key,
                        "location": "output",
                        "type": "hadamard",
                        "block_size": bs_r2,
                        "sign_seed": seed,
                        "scope": "unit_local",
                        "role": "R2",
                    }
                )
        else:
            online.append(
                {
                    "target": v_key[: -len(".weight")],
                    "location": "output",
                    "type": "hadamard",
                    "block_size": bs_r2,
                    "sign_seed": seed,
                    "inverse": False,
                    "scope": "unit_local",
                    "role": "R2",
                }
            )
            online.append(
                {
                    "target": o_key[: -len(".weight")],
                    "location": "input",
                    "type": "hadamard",
                    "block_size": bs_r2,
                    "sign_seed": seed,
                    "inverse": True,
                    "scope": "unit_local",
                    "role": "R2",
                }
            )

    # R3: online post-RoPE Q/K head-wise Hadamard rotation (bounded to head_dim when provided, else capped at 128)
    q_key = next((k for k in out_weights if k.endswith("q_proj.weight") and out_weights[k].ndim == 2), None)
    k_key = next((k for k in out_weights if k.endswith("k_proj.weight") and out_weights[k].ndim == 2), None)
    if cfg.method in ("hadamard", "quarot") and q_key is not None and k_key is not None:
        if cfg.mode == "offline_only":
            raise ValueError(
                "Refusing offline_only for non-fusable R3 post-RoPE Q/K rotation; "
                "online post_rope_qk transform is required"
            )
        w_q, w_k = out_weights[q_key], out_weights[k_key]
        if head_dim is not None:
            bs_r3 = _resolve_head_block_size(cfg.block_size, head_dim, int(w_q.shape[0]))
        else:
            gcd_qk = math.gcd(int(w_q.shape[0]), int(w_k.shape[0]))
            bs_r3 = _resolve_block_size(cfg.block_size, gcd_qk)
            _validate_block_size(bs_r3, int(w_q.shape[0]))
        _validate_block_size(bs_r3, int(w_k.shape[0]))
        attn_target = q_key.rsplit(".", 2)[0] if "." in q_key else q_key[: -len(".weight")]
        online.append(
            {
                "target": attn_target,
                "location": "post_rope_qk",
                "type": "hadamard",
                "block_size": bs_r3,
                "sign_seed": seed,
                "scope": "unit_local",
                "role": "R3",
            }
        )

    # R4: non-fusable online input rotation on down_proj (dense + shared/routed experts)
    down_keys = [k for k in out_weights if k.endswith("down_proj.weight") and out_weights[k].ndim == 2]
    for key in down_keys:
        down_calib = (
            _compute_down_proj_calib(key, out_weights[key], out_weights, calib_inputs)
            if cfg.method == "spinquant"
            else calib_inputs
        )
        _apply_nonfusable_input_rotation(
            key=key,
            target_name=key[: -len(".weight")],
            out_weights=out_weights,
            calib_inputs=down_calib,
            cfg=cfg,
            fused=fused,
            online=online,
            role="R4",
        )

    return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)


def apply_unit_rotation(
    unit: LayerUnit,
    weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
    head_dim: int | None = None,
    *,
    final_norm_weight: torch.Tensor | None = None,
    fold_final_norm: bool = False,
) -> RotationResult:
    """Apply Stage-0 global R1 or unit-local R2/R3/R4/lm_head rotation with tied-weight safety."""
    if cfg.block_size is not None:
        _validate_block_size(cfg.block_size)

    out_weights = dict(weights)

    if cfg.scope == "stage0_global":
        return _apply_stage0_global_rotation(
            unit,
            out_weights,
            calib_inputs,
            cfg,
            final_norm_weight=final_norm_weight,
            fold_final_norm=fold_final_norm,
        )

    if unit.tied_to is not None:
        return _apply_tied_unit_rotation(unit, out_weights, calib_inputs, cfg)

    if unit.kind == "decoder":
        has_decoder_projs = any(
            k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "down_proj.weight"))
            for k in out_weights
        )
        if has_decoder_projs:
            return _apply_decoder_local_rotation(out_weights, calib_inputs, cfg, head_dim=head_dim)

    # Untied lm_head or generic local linear unit
    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    if calib_inputs is not None and cfg.block_size is not None:
        _validate_block_size(cfg.block_size, int(calib_inputs.shape[-1]))

    linear_keys = [k for k, w in out_weights.items() if k.endswith(".weight") and w.ndim == 2]
    for key in linear_keys:
        target_name = unit.name if unit.kind == "lm_head" else key[: -len(".weight")]
        _apply_nonfusable_input_rotation(
            key=key,
            target_name=target_name,
            out_weights=out_weights,
            calib_inputs=calib_inputs,
            cfg=cfg,
            fused=fused,
            online=online,
        )

    return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)
