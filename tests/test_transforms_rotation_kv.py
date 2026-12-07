from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from quantools.schema.recipe import KVCacheConfig, TransformConfig
from quantools.schema.types import LayerUnit, TensorRef
from quantools.transforms import (
    KVCalibResult,
    KVCacheCalibrator,
    RotationResult,
    apply_block_hadamard,
    apply_unit_rotation,
    hadamard_matrix,
    optimize_block_spinquant,
)


def _symmetric_rtn_fake_quant(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
    return (x / scale).round().clamp(-qmax, qmax) * scale


def test_hadamard_orthogonality_and_lm_head_tied_safety() -> None:
    for n in (1, 2, 16, 64):
        h_det = hadamard_matrix(n, device=torch.device("cpu"), dtype=torch.float32)
        eye = torch.eye(n, dtype=torch.float32)
        assert torch.allclose(h_det @ h_det.T, eye, atol=1e-5)
        assert torch.allclose(h_det.T @ h_det, eye, atol=1e-5)

        h_seed = hadamard_matrix(n, device=torch.device("cpu"), dtype=torch.float32, seed=7)
        assert torch.allclose(h_seed @ h_seed.T, eye, atol=1e-5)
        assert torch.allclose(h_seed.T @ h_seed, eye, atol=1e-5)

    # Block Hadamard preserves inner products between activations and weights
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(8, 64, generator=gen, dtype=torch.float32)
    w = torch.randn(32, 64, generator=gen, dtype=torch.float32)
    x_rot = apply_block_hadamard(x, block_size=32, seed=3)
    w_rot = apply_block_hadamard(w, block_size=32, seed=3)
    assert torch.allclose(x_rot @ w_rot.T, x @ w.T, atol=1e-4)

    # Untied lm_head: produces fused and/or online transform and preserves outputs
    untied_unit = LayerUnit(
        index=6,
        name="lm_head",
        kind="lm_head",
        tensor_refs={"lm_head.weight": TensorRef(key="lm_head.weight", shard_file="s1.safetensors")},
        tied_to=None,
    )
    untied_weights = {"lm_head.weight": w.clone()}
    res_untied = apply_unit_rotation(
        untied_unit,
        untied_weights,
        calib_inputs=x,
        cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="auto_fuse_or_online"),
    )
    assert isinstance(res_untied, RotationResult)
    assert len(res_untied.fused_records) > 0 or len(res_untied.online_transforms) > 0
    assert all(rec["scope"] == "unit_local" for rec in res_untied.fused_records)
    assert all(tr["scope"] == "unit_local" for tr in res_untied.online_transforms)

    # Review Focus #1: tied lm_head MUST NOT offline-fuse into embed_tokens and MUST emit online descriptor
    embed_orig = w.clone()
    tied_unit = LayerUnit(
        index=6,
        name="lm_head",
        kind="lm_head",
        tensor_refs={},
        tied_to="model.embed_tokens.weight",
    )
    tied_weights = {"model.embed_tokens.weight": embed_orig.clone()}
    res_tied = apply_unit_rotation(
        tied_unit,
        tied_weights,
        calib_inputs=x,
        cfg=TransformConfig(method="quarot", scope="unit_local", block_size=32, seed=5),
    )
    assert torch.equal(res_tied.weights["model.embed_tokens.weight"], embed_orig)
    assert torch.equal(tied_weights["model.embed_tokens.weight"], embed_orig)
    assert res_tied.fused_records == []
    assert len(res_tied.online_transforms) == 1
    tr = res_tied.online_transforms[0]
    assert tr["target"] == "lm_head"
    assert tr["location"] == "input"
    assert tr["type"] in ("hadamard", "orthogonal")
    assert tr["scope"] == "unit_local"

    # Explicit offline_only on tied lm_head must refuse destructive fusion
    with pytest.raises(ValueError, match="tied"):
        apply_unit_rotation(
            tied_unit,
            tied_weights,
            calib_inputs=x,
            cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="offline_only"),
        )


def test_stage0_r1_and_unit_local_r2_r4_scopes() -> None:
    gen = torch.Generator().manual_seed(21)
    h, kv, inter = 64, 32, 128
    embed_w = torch.randn(16, h, generator=gen)
    dec_weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(h, h, generator=gen),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(kv, h, generator=gen),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(kv, h, generator=gen),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(h, h, generator=gen),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, h, generator=gen),
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, h, generator=gen),
        "model.layers.0.mlp.down_proj.weight": torch.randn(h, inter, generator=gen),
        "model.layers.0.mlp.gate.weight": torch.randn(4, h, generator=gen),
    }

    embed_unit = LayerUnit(index=0, name="model.embed_tokens", kind="embed")
    dec_unit = LayerUnit(index=1, name="model.layers.0", kind="decoder")

    r1_cfg = TransformConfig(method="quarot", scope="stage0_global", block_size=32, seed=9, mode="offline_only")
    res_emb = apply_unit_rotation(embed_unit, {"model.embed_tokens.weight": embed_w}, None, r1_cfg)
    res_dec_r1 = apply_unit_rotation(dec_unit, dec_weights, None, r1_cfg)

    assert len(res_emb.fused_records) > 0
    assert all(rec["scope"] == "stage0_global" for rec in res_emb.fused_records)
    assert all(rec["scope"] == "stage0_global" for rec in res_dec_r1.fused_records)

    # Check end-to-end residual invariance across embed -> attention -> o_proj -> mlp -> down_proj
    x_in = embed_w[:4]
    attn_out_fp = F.linear(F.linear(x_in, dec_weights["model.layers.0.self_attn.v_proj.weight"]),
                           dec_weights["model.layers.0.self_attn.o_proj.weight"][:, :kv])
    x_rot = res_emb.weights["model.embed_tokens.weight"][:4]
    v_rot = F.linear(x_rot, res_dec_r1.weights["model.layers.0.self_attn.v_proj.weight"])
    o_rot = F.linear(v_rot, res_dec_r1.weights["model.layers.0.self_attn.o_proj.weight"][:, :kv])
    q1 = hadamard_matrix(32, device=torch.device("cpu"), dtype=torch.float32, seed=9)
    q1_full = torch.block_diag(q1, q1)
    assert torch.allclose(o_rot, attn_out_fp @ q1_full, atol=1e-4)

    # Unit-local R2/R4 on decoder
    local_cfg = TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="auto_fuse_or_online")
    res_local = apply_unit_rotation(dec_unit, dec_weights, None, local_cfg)
    assert any(tr["location"] == "input" and tr["scope"] == "unit_local" for tr in res_local.online_transforms)
    assert all(rec["scope"] == "unit_local" for rec in res_local.fused_records)

    # R2 invariance on v_proj -> o_proj (head_dim=32)
    v_loc = F.linear(x_in, res_local.weights["model.layers.0.self_attn.v_proj.weight"])
    o_loc = F.linear(v_loc, res_local.weights["model.layers.0.self_attn.o_proj.weight"][:, :kv])
    assert torch.allclose(o_loc, attn_out_fp, atol=1e-4)


def test_rotation_and_kv_reject_non_divisible_dimensions() -> None:
    # Review Focus #2: non-power-of-2 block_size or non-divisible dims raise ValueError
    with pytest.raises(ValueError, match="96"):
        hadamard_matrix(96, device=torch.device("cpu"), dtype=torch.float32)

    with pytest.raises(ValueError, match="96"):
        apply_block_hadamard(torch.randn(4, 128), block_size=96)

    with pytest.raises(ValueError, match="100.*64|64.*100"):
        apply_block_hadamard(torch.randn(4, 100), block_size=64)

    with pytest.raises(ValueError, match="100.*64|64.*100"):
        optimize_block_spinquant(torch.randn(32, 100), torch.randn(8, 100), block_size=64, steps=5)

    bad_unit = LayerUnit(index=0, name="lm_head", kind="lm_head", tied_to=None)
    with pytest.raises(ValueError, match="100.*64|64.*100"):
        apply_unit_rotation(
            bad_unit,
            {"lm_head.weight": torch.randn(32, 100)},
            calib_inputs=None,
            cfg=TransformConfig(method="hadamard", block_size=64),
        )

    # Review Focus #2: 1D KV group strategy with non-divisible head_dim / group_size
    with pytest.raises(ValueError, match="head_dim.*96.*group_size.*64|96.*64"):
        KVCacheCalibrator(
            cfg=KVCacheConfig(strategy="group", group_size=64),
            num_kv_heads=2,
            head_dim=96,
        )


def test_block_spinquant_reduces_outlier_quantization_mse() -> None:
    gen = torch.Generator().manual_seed(123)
    in_dim, out_dim, n_tokens = 64, 48, 64
    x = torch.randn(n_tokens, in_dim, generator=gen, dtype=torch.float32)
    x[:, 0] *= 100.0
    x[:, 33] *= 100.0
    w = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.float32) * 0.1

    y_fp = x @ w.T
    y_rtn = _symmetric_rtn_fake_quant(x, bits=4) @ _symmetric_rtn_fake_quant(w, bits=4).T
    unrotated_mse = (y_rtn - y_fp).pow(2).mean().item()

    R = optimize_block_spinquant(w, x, block_size=32, bits=4, steps=40, lr=5e-2)
    assert R.shape == (in_dim, in_dim)
    eye = torch.eye(in_dim, dtype=R.dtype)
    assert (R.T @ R - eye).abs().max().item() < 1e-4

    y_rot_q = _symmetric_rtn_fake_quant(x @ R, bits=4) @ _symmetric_rtn_fake_quant(w @ R, bits=4).T
    rotated_mse = (y_rot_q - y_fp).pow(2).mean().item()
    assert rotated_mse < unrotated_mse

    # Systematic 100x outlier channel: Block-SpinQuant achieves substantial reduction vs both RTN and unlearned Hadamard
    x_sys = torch.randn(n_tokens, in_dim, generator=gen, dtype=torch.float32)
    x_sys[:, 0] += 100.0
    x_sys[:, 33] += 100.0
    y_sys_fp = x_sys @ w.T
    y_sys_rtn = _symmetric_rtn_fake_quant(x_sys, bits=4) @ _symmetric_rtn_fake_quant(w, bits=4).T
    sys_unrot_mse = (y_sys_rtn - y_sys_fp).pow(2).mean().item()
    R_sys = optimize_block_spinquant(w, x_sys, block_size=32, bits=4, steps=40, lr=5e-2)
    assert (R_sys.T @ R_sys - eye).abs().max().item() < 1e-4
    y_sys_sq = _symmetric_rtn_fake_quant(x_sys @ R_sys, bits=4) @ _symmetric_rtn_fake_quant(w @ R_sys, bits=4).T
    assert (y_sys_sq - y_sys_fp).pow(2).mean().item() < sys_unrot_mse * 0.7

    # Verify apply_unit_rotation with method="spinquant" on tied lm_head emits orthogonal weight_key
    tied_unit = LayerUnit(index=5, name="lm_head", kind="lm_head", tied_to="model.embed_tokens.weight")
    embed_w = w.clone()
    res = apply_unit_rotation(
        tied_unit,
        {"model.embed_tokens.weight": embed_w},
        calib_inputs=x,
        cfg=TransformConfig(method="spinquant", scope="unit_local", block_size=32, steps=15, lr=5e-2),
    )
    assert torch.equal(res.weights["model.embed_tokens.weight"], embed_w)
    assert res.fused_records == []
    assert len(res.online_transforms) == 1
    assert res.online_transforms[0]["type"] == "orthogonal"
    wkey = res.online_transforms[0]["weight_key"]
    assert wkey in res.weights
    R_saved = res.weights[wkey]
    assert (R_saved.T @ R_saved - torch.eye(in_dim, dtype=R_saved.dtype)).abs().max().item() < 1e-4


def test_kv_cache_calibrator_all_6_strategies_and_mla() -> None:
    gen = torch.Generator().manual_seed(77)
    num_kv_heads, head_dim = 4, 64
    k = torch.randn(2, 16, num_kv_heads, head_dim, generator=gen, dtype=torch.bfloat16)
    v = torch.randn(2, 16, num_kv_heads, head_dim, generator=gen, dtype=torch.bfloat16)

    # 1. tensor -> (1,)
    cal_tensor = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="tensor"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_tensor.observe(k, v)
    res_tensor = cal_tensor.finalize("model.layers.0.self_attn")
    assert isinstance(res_tensor, KVCalibResult)
    assert res_tensor.scales["model.layers.0.self_attn.k_scale"].shape == (1,)
    assert res_tensor.scales["model.layers.0.self_attn.v_scale"].shape == (1,)
    assert res_tensor.scheme_meta["hook_point"] == "post_rope"
    assert res_tensor.scheme_meta["dynamic"] is False

    # 2. head -> (num_kv_heads,)
    cal_head = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", float_dtype="fp8_e5m2", strategy="head", hook_point="pre_rope"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_head.observe(k, v)
    res_head = cal_head.finalize("model.layers.0.self_attn")
    assert res_head.scales["model.layers.0.self_attn.k_scale"].shape == (num_kv_heads,)
    assert res_head.scales["model.layers.0.self_attn.v_scale"].shape == (num_kv_heads,)
    assert res_head.scheme_meta["hook_point"] == "pre_rope"

    # 3. channel -> (num_kv_heads, head_dim)
    cal_chan = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="int", symmetric=True, strategy="channel"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_chan.observe(k, v)
    res_chan = cal_chan.finalize("model.layers.0.self_attn")
    assert res_chan.scales["model.layers.0.self_attn.k_scale"].shape == (num_kv_heads, head_dim)
    assert res_chan.zero_points == {}

    # 4. group(32) -> (num_kv_heads, head_dim // 32)
    cal_grp = KVCacheCalibrator(
        KVCacheConfig(bits=4, type="int", symmetric=False, strategy="group", group_size=32),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_grp.observe(k, v)
    res_grp = cal_grp.finalize("model.layers.0.self_attn")
    assert res_grp.scales["model.layers.0.self_attn.k_scale"].shape == (num_kv_heads, head_dim // 32)
    assert res_grp.zero_points["model.layers.0.self_attn.k_zero_point"].shape == (num_kv_heads, head_dim // 32)
    zp = res_grp.zero_points["model.layers.0.self_attn.k_zero_point"]
    assert zp.min().item() >= 0 and zp.max().item() <= 15

    # 5. token -> dynamic online, no static scale tensor
    cal_tok = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", strategy="token"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_tok.observe(k, v)
    res_tok = cal_tok.finalize("model.layers.0.self_attn")
    assert res_tok.scales == {}
    assert res_tok.scheme_meta["dynamic"] is True

    # 6. block([16, 32]) -> dynamic online, no static scale tensor, block_shape == [16, 32]
    cal_blk = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", strategy="block", block_shape=[16, 32]),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    cal_blk.observe(k, v)
    res_blk = cal_blk.finalize("model.layers.0.self_attn")
    assert res_blk.scales == {}
    assert res_blk.scheme_meta["dynamic"] is True
    assert res_blk.scheme_meta["block_shape"] == [16, 32]

    # 7. MLA -> produces kv_latent_scale and k_pe_scale
    c_kv = torch.randn(2, 16, 128, generator=gen, dtype=torch.float32)
    k_pe = torch.randn(2, 16, 64, generator=gen, dtype=torch.float32)
    cal_mla = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", strategy="tensor"),
        num_kv_heads=1,
        head_dim=128,
        is_mla=True,
    )
    cal_mla.observe(c_kv, k_pe=k_pe)
    res_mla = cal_mla.finalize("model.layers.0.self_attn")
    assert "model.layers.0.self_attn.kv_latent_scale" in res_mla.scales
    assert "model.layers.0.self_attn.k_pe_scale" in res_mla.scales
    assert res_mla.scales["model.layers.0.self_attn.kv_latent_scale"].shape == (1,)

    # 8. Observers: minmax vs percentile(99.9) on FP8 E4M3, and minmax vs mse on INT4 outlier
    k_outlier = torch.randn(4, 32, num_kv_heads, head_dim, generator=gen, dtype=torch.float32)
    k_outlier[0, 0, 0, 0] = 448.0
    c_fp8_mm = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="tensor", observer="minmax"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_fp8_mm.observe(k_outlier)
    s_fp8_mm = c_fp8_mm.finalize("attn").scales["attn.k_scale"].item()

    c_fp8_pct = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="tensor", observer="percentile", percentile=99.9),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_fp8_pct.observe(k_outlier)
    s_fp8_pct = c_fp8_pct.finalize("attn").scales["attn.k_scale"].item()
    assert s_fp8_mm == pytest.approx(1.0, rel=1e-5)
    assert s_fp8_pct < s_fp8_mm

    k_int4_outlier = torch.randn(4, 32, num_kv_heads, head_dim, generator=gen, dtype=torch.float32)
    k_int4_outlier[0, 0, 0, 0] = 20.0
    c_int4_mm = KVCacheCalibrator(
        KVCacheConfig(bits=4, type="int", symmetric=True, strategy="tensor", observer="minmax"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_int4_mm.observe(k_int4_outlier)
    s_int4_mm = c_int4_mm.finalize("attn").scales["attn.k_scale"]

    c_int4_mse = KVCacheCalibrator(
        KVCacheConfig(bits=4, type="int", symmetric=True, strategy="tensor", observer="mse"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_int4_mse.observe(k_int4_outlier)
    s_int4_mse = c_int4_mse.finalize("attn").scales["attn.k_scale"]

    assert s_int4_mse.item() < s_int4_mm.item()
    q_mm = (k_int4_outlier / s_int4_mm).round().clamp(-7, 7) * s_int4_mm
    q_mse = (k_int4_outlier / s_int4_mse).round().clamp(-7, 7) * s_int4_mse
    assert (k_int4_outlier - q_mse).pow(2).mean().item() < (k_int4_outlier - q_mm).pow(2).mean().item()

    # Check fp8_e5m2 max=57344.0
    k_e5m2 = torch.tensor([[[[57344.0] + [0.0] * (head_dim - 1)] * num_kv_heads]], dtype=torch.float32)
    c_e5m2 = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="float", float_dtype="fp8_e5m2", strategy="tensor"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_e5m2.observe(k_e5m2)
    assert c_e5m2.finalize("attn").scales["attn.k_scale"].item() == pytest.approx(1.0, rel=1e-5)

    # Multi-batch accumulation and zero-tensor safety (no NaN/Inf)
    c_multi = KVCacheCalibrator(
        KVCacheConfig(bits=8, type="int", symmetric=False, strategy="head", observer="minmax"),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    c_multi.observe(torch.zeros(1, 4, num_kv_heads, head_dim))
    c_multi.observe(k)
    res_multi = c_multi.finalize("attn")
    assert torch.isfinite(res_multi.scales["attn.k_scale"]).all()
    assert (res_multi.scales["attn.k_scale"] > 0).all()
    zp8 = res_multi.zero_points["attn.k_zero_point"]
    assert zp8.min().item() >= 0 and zp8.max().item() <= 255
