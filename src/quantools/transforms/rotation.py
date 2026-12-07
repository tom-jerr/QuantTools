from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from quantools.schema.recipe import TransformConfig
from quantools.schema.types import LayerUnit

_RESIDUAL_INPUT_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_a_proj.weight",
    "kv_a_proj_with_mqa.weight",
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


def apply_block_hadamard(x: torch.Tensor, block_size: int, seed: int | None = None) -> torch.Tensor:
    """Apply block-diagonal orthonormal Hadamard transform along the last dimension of x."""
    if x.ndim < 1:
        raise ValueError(f"Expected tensor with at least 1 dimension, got shape {tuple(x.shape)}")
    return _apply_block_matrix(x, block_size=block_size, seed=seed, dim=-1, transpose=False)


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
) -> RotationResult:
    dim = _infer_feature_dim(out_weights, calib_inputs, cfg)
    bs = _resolve_block_size(cfg.block_size, dim)
    if calib_inputs is not None:
        _validate_block_size(bs, int(calib_inputs.shape[-1]))
    seed = _resolve_seed(cfg)

    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    if cfg.mode == "online_only":
        location = "output" if unit.kind == "embed" else "input"
        online.append(
            {
                "target": unit.name,
                "location": location,
                "type": "hadamard",
                "block_size": bs,
                "sign_seed": seed,
                "scope": "stage0_global",
                "role": "R1",
            }
        )
        return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)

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
        for key, w in list(out_weights.items()):
            if w.ndim != 2:
                continue
            if key.endswith(_RESIDUAL_INPUT_SUFFIXES):
                _validate_block_size(bs, int(w.shape[1]))
                out_weights[key] = _apply_block_matrix(w, bs, seed, dim=-1)
                fused.append(
                    {
                        "target": key,
                        "location": "input",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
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
    elif unit.kind == "final_norm":
        fused.append(
            {
                "target": unit.name,
                "location": "residual",
                "type": "hadamard",
                "block_size": bs,
                "sign_seed": seed,
                "scope": "stage0_global",
                "role": "R1",
            }
        )
    else:
        for key, w in list(out_weights.items()):
            if key.endswith(".weight") and w.ndim == 2:
                _validate_block_size(bs, int(w.shape[1]))
                out_weights[key] = _apply_block_matrix(w, bs, seed, dim=-1)
                fused.append(
                    {
                        "target": key,
                        "location": "input",
                        "type": "hadamard",
                        "block_size": bs,
                        "sign_seed": seed,
                        "scope": "stage0_global",
                        "role": "R1",
                    }
                )

    return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)


def _apply_linear_input_rotation(
    key: str,
    target_name: str,
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
    fused: list[dict[str, Any]],
    online: list[dict[str, Any]],
    role: str | None = None,
) -> None:
    """Apply input-side rotation to a 2D linear weight and record fused/online metadata."""
    w = out_weights[key]
    in_features = int(w.shape[1])
    bs = _resolve_block_size(cfg.block_size, in_features)
    seed = _resolve_seed(cfg)
    extra = {"role": role} if role is not None else {}

    if cfg.method == "spinquant" and calib_inputs is not None and calib_inputs.shape[-1] == in_features:
        r_mat = optimize_block_spinquant(w, calib_inputs, bs, steps=cfg.steps, lr=cfg.lr)
        if cfg.mode != "online_only":
            out_weights[key] = (w.to(r_mat.dtype) @ r_mat).to(dtype=w.dtype)
            fused.append({"target": key, "location": "input", "type": "orthogonal", "scope": cfg.scope, **extra})
        if cfg.mode != "offline_only":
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

    if cfg.mode != "online_only":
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
    if cfg.mode != "offline_only":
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


def _apply_decoder_local_rotation(
    out_weights: dict[str, torch.Tensor],
    calib_inputs: torch.Tensor | None,
    cfg: TransformConfig,
) -> RotationResult:
    seed = _resolve_seed(cfg)
    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    if calib_inputs is not None and cfg.block_size is not None:
        _validate_block_size(cfg.block_size, int(calib_inputs.shape[-1]))

    # R2: orthogonal head rotation between v_proj output and o_proj input
    v_key = next((k for k in out_weights if k.endswith("v_proj.weight") and out_weights[k].ndim == 2), None)
    o_key = next((k for k in out_weights if k.endswith("o_proj.weight") and out_weights[k].ndim == 2), None)
    if v_key is not None and o_key is not None:
        w_v, w_o = out_weights[v_key], out_weights[o_key]
        bs_r2 = _resolve_block_size(cfg.block_size, int(w_v.shape[0]))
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
        else:
            online.append(
                {
                    "target": o_key[: -len(".weight")],
                    "location": "input",
                    "type": "hadamard",
                    "block_size": bs_r2,
                    "sign_seed": seed,
                    "scope": "unit_local",
                    "role": "R2",
                }
            )

    # R4: online input rotation on down_proj (dense + shared/routed experts)
    down_keys = [k for k in out_weights if k.endswith("down_proj.weight") and out_weights[k].ndim == 2]
    for key in down_keys:
        _apply_linear_input_rotation(
            key=key,
            target_name=key[: -len(".weight")],
            out_weights=out_weights,
            calib_inputs=calib_inputs,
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
) -> RotationResult:
    """Apply Stage-0 global R1 or unit-local R2/R4/lm_head rotation with tied-weight safety."""
    if cfg.block_size is not None:
        _validate_block_size(cfg.block_size)

    out_weights = dict(weights)

    if unit.tied_to is not None:
        return _apply_tied_unit_rotation(unit, out_weights, calib_inputs, cfg)

    if cfg.scope == "stage0_global":
        return _apply_stage0_global_rotation(unit, out_weights, calib_inputs, cfg)

    if unit.kind == "decoder":
        has_decoder_projs = any(
            k.endswith(("v_proj.weight", "o_proj.weight", "down_proj.weight")) for k in out_weights
        )
        if has_decoder_projs:
            return _apply_decoder_local_rotation(out_weights, calib_inputs, cfg)

    # Untied lm_head or generic local linear unit
    fused: list[dict[str, Any]] = []
    online: list[dict[str, Any]] = []

    if calib_inputs is not None and cfg.block_size is not None:
        _validate_block_size(cfg.block_size, int(calib_inputs.shape[-1]))

    linear_keys = [k for k, w in out_weights.items() if k.endswith(".weight") and w.ndim == 2]
    for key in linear_keys:
        target_name = unit.name if unit.kind == "lm_head" else key[: -len(".weight")]
        _apply_linear_input_rotation(
            key=key,
            target_name=target_name,
            out_weights=out_weights,
            calib_inputs=calib_inputs,
            cfg=cfg,
            fused=fused,
            online=online,
        )

    return RotationResult(weights=out_weights, online_transforms=online, fused_records=fused)
