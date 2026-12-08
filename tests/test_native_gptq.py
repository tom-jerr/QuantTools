from __future__ import annotations

import torch

from quantools.backends.native_gptq import NativeGPTQBackend, gptq_quantize_channel_symmetric_int
from quantools.backends.registry import DEFAULT_REGISTRY
from quantools.schema.recipe import QuantScheme, ResolvedModuleConfig
from quantools.schema.types import ActivationBatch, LayerUnit


def test_native_gptq_registered() -> None:
    backend = DEFAULT_REGISTRY.get("native_gptq")
    assert isinstance(backend, NativeGPTQBackend)
    assert backend.name == "native_gptq"


def test_gptq_reduces_activation_weighted_error_vs_rtn() -> None:
    torch.manual_seed(0)
    out_f, in_f = 64, 128
    w = torch.randn(out_f, in_f) * 0.1
    # Inject a few weight outliers per row so MSE clipping + Hessian compensation clearly improves output error
    w[:, 0] *= 8.0
    x = torch.randn(512, in_f)
    x[:, 1:16] *= 4.0  # salient activation channels
    h = (2.0 / x.shape[0]) * (x.T @ x)

    # Naive RTN
    s_rtn = w.abs().amax(dim=1, keepdim=True) / 127.0
    w_rtn = torch.round(w / s_rtn).clamp(-127, 127) * s_rtn
    err_rtn = ((x @ w.T) - (x @ w_rtn.T)).pow(2).mean().item()

    # Native GPTQ + MSE scale clipping
    q_gptq, s_gptq = gptq_quantize_channel_symmetric_int(w, h, bits=8, actorder=True, mse_clip=True)
    assert q_gptq.dtype == torch.int8
    assert s_gptq.shape == (out_f,)
    w_gptq = q_gptq.to(torch.float32) * s_gptq.unsqueeze(1)
    err_gptq = ((x @ w.T) - (x @ w_gptq.T)).pow(2).mean().item()

    assert err_gptq < err_rtn


def test_native_gptq_quantize_unit_emits_compressed_tensors() -> None:
    torch.manual_seed(1)
    unit = LayerUnit(index=0, name="lm_head", kind="lm_head")
    weights = {"lm_head.weight": torch.randn(32, 64, dtype=torch.bfloat16)}
    calib = ActivationBatch(hidden_states=torch.randn(4, 16, 64, dtype=torch.bfloat16))
    scheme = QuantScheme(
        backend="native_gptq",
        algorithm="gptq",
        w_bits=8,
        w_type="int",
        w_symmetric=True,
        w_strategy="channel",
        a_bits=8,
        a_type="int",
        a_symmetric=True,
        a_dynamic=True,
        a_strategy="token",
    )
    cfg = ResolvedModuleConfig(unit_name="lm_head", module_name="lm_head", scheme=scheme)
    res = NativeGPTQBackend().quantize_unit(unit, weights, calib, cfg)
    assert res.tensors["lm_head.weight"].dtype == torch.int8
    assert res.tensors["lm_head.weight_scale"].shape == (32,)
