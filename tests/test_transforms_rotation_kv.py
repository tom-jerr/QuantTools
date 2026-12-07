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


def test_kv_cache_over_buffer_limit_subsamples_cleanly() -> None:
    # Critical #1: > 131,072 samples triggers math.ceil subsampling in both single-batch & multi-batch paths
    gen = torch.Generator().manual_seed(99)
    num_kv_heads, head_dim = 4, 64
    big_batch = torch.randn(4, 130, num_kv_heads, head_dim, generator=gen, dtype=torch.float32)  # 133,120 elems
    second_batch = torch.randn(4, 64, num_kv_heads, head_dim, generator=gen, dtype=torch.float32)  # 65,536 elems

    for obs in ("percentile", "mse"):
        cal = KVCacheCalibrator(
            KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="tensor", observer=obs),
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        cal.observe(big_batch)
        cal.observe(second_batch)
        res = cal.finalize("model.layers.0.self_attn")
        s = res.scales["model.layers.0.self_attn.k_scale"]
        assert s.shape == (1,)
        assert torch.isfinite(s).all() and (s > 0).all()


def test_stage0_r1_tied_lm_head_and_rmsnorm_bias_invariance() -> None:
    # Finding #3 & #7: Stage-0 R1 handles tied lm_head cleanly, folds non-unit RMSNorm weights, and rotates output biases
    gen = torch.Generator().manual_seed(55)
    h, kv, inter = 64, 32, 128

    def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight

    embed_w = torch.randn(16, h, generator=gen)
    dec_weights = {
        "model.layers.0.input_layernorm.weight": torch.rand(h, generator=gen) + 0.5,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(h, h, generator=gen) * 0.2,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(kv, h, generator=gen) * 0.2,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(kv, h, generator=gen) * 0.2,
        "model.layers.0.self_attn.v_proj.bias": torch.randn(kv, generator=gen) * 0.1,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(h, kv, generator=gen) * 0.2,
        "model.layers.0.self_attn.o_proj.bias": torch.randn(h, generator=gen) * 0.1,
        "model.layers.0.post_attention_layernorm.weight": torch.rand(h, generator=gen) + 0.5,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, h, generator=gen) * 0.2,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, h, generator=gen) * 0.2,
        "model.layers.0.mlp.down_proj.weight": torch.randn(h, inter, generator=gen) * 0.2,
        "model.layers.0.mlp.down_proj.bias": torch.randn(h, generator=gen) * 0.1,
        "model.layers.0.mlp.gate.weight": torch.randn(4, h, generator=gen) * 0.2,
    }

    r1_cfg = TransformConfig(method="quarot", scope="stage0_global", block_size=32, seed=9, mode="offline_only")
    embed_unit = LayerUnit(index=0, name="model.embed_tokens", kind="embed")
    dec_unit = LayerUnit(index=1, name="model.layers.0", kind="decoder")
    tied_lm_unit = LayerUnit(index=2, name="lm_head", kind="lm_head", tied_to="model.embed_tokens.weight")

    res_emb = apply_unit_rotation(embed_unit, {"model.embed_tokens.weight": embed_w}, None, r1_cfg)
    res_dec = apply_unit_rotation(dec_unit, dec_weights, None, r1_cfg)
    # Tied lm_head under Stage-0 R1 offline_only must NOT raise or double-rotate
    res_tied_r1 = apply_unit_rotation(
        tied_lm_unit,
        {"model.embed_tokens.weight": res_emb.weights["model.embed_tokens.weight"].clone()},
        None,
        r1_cfg,
    )
    assert res_tied_r1.online_transforms == []
    assert torch.equal(
        res_tied_r1.weights["model.embed_tokens.weight"],
        res_emb.weights["model.embed_tokens.weight"],
    )
    assert res_tied_r1.fused_records[0]["inherited_from"] == "model.embed_tokens.weight"

    # RMSNorm weights folded into projections must become ones
    assert torch.equal(res_dec.weights["model.layers.0.input_layernorm.weight"], torch.ones(h))
    assert torch.equal(res_dec.weights["model.layers.0.post_attention_layernorm.weight"], torch.ones(h))

    # Full decoder block residual invariance with non-unit RMSNorm + biases
    def run_decoder_block(x_in: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
        h_in = rmsnorm(x_in, w["model.layers.0.input_layernorm.weight"])
        v = F.linear(h_in, w["model.layers.0.self_attn.v_proj.weight"], w["model.layers.0.self_attn.v_proj.bias"])
        attn_out = F.linear(v, w["model.layers.0.self_attn.o_proj.weight"], w["model.layers.0.self_attn.o_proj.bias"])
        mid = x_in + attn_out
        h_post = rmsnorm(mid, w["model.layers.0.post_attention_layernorm.weight"])
        g = F.linear(h_post, w["model.layers.0.mlp.gate_proj.weight"])
        u = F.linear(h_post, w["model.layers.0.mlp.up_proj.weight"])
        mlp_out = F.linear(
            F.silu(g) * u, w["model.layers.0.mlp.down_proj.weight"], w["model.layers.0.mlp.down_proj.bias"]
        )
        return mid + mlp_out

    q1 = hadamard_matrix(32, device=torch.device("cpu"), dtype=torch.float32, seed=9)
    q1_full = torch.block_diag(q1, q1)
    x_fp = embed_w[:6]
    y_fp = run_decoder_block(x_fp, dec_weights)
    y_rot = run_decoder_block(res_emb.weights["model.embed_tokens.weight"][:6], res_dec.weights)
    assert torch.allclose(y_rot, y_fp @ q1_full, atol=1e-4)

    # final_norm standalone vs co-present lm_head
    fn_unit = LayerUnit(index=3, name="model.norm", kind="final_norm")
    fn_w = torch.rand(h, generator=gen) + 0.5
    res_fn_alone = apply_unit_rotation(fn_unit, {"model.norm.weight": fn_w.clone()}, None, r1_cfg)
    assert torch.equal(res_fn_alone.weights["model.norm.weight"], fn_w)
    assert res_fn_alone.fused_records[0]["norm_folded"] is False

    lm_w = torch.randn(16, h, generator=gen)
    res_fn_with_lm = apply_unit_rotation(
        fn_unit, {"model.norm.weight": fn_w.clone(), "lm_head.weight": lm_w.clone()}, None, r1_cfg
    )
    assert torch.equal(res_fn_with_lm.weights["model.norm.weight"], torch.ones(h))
    assert res_fn_with_lm.fused_records[0]["norm_folded"] is True
    normed = rmsnorm(y_fp, fn_w) @ lm_w.T
    normed_rot = rmsnorm(y_rot, res_fn_with_lm.weights["model.norm.weight"]) @ res_fn_with_lm.weights["lm_head.weight"].T
    assert torch.allclose(normed_rot, normed, atol=1e-4)


def test_r2_r3_gqa_head_dim_and_r4_spinquant_and_mode_equivalence() -> None:
    # Findings #2, #4, #5, #6
    gen = torch.Generator().manual_seed(66)
    h, head_dim, num_heads, num_kv_heads, inter = 128, 32, 4, 2, 64
    kv_dim = num_kv_heads * head_dim  # 64 (different from head_dim=32!)

    dec_weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(num_heads * head_dim, h, generator=gen) * 0.1,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(kv_dim, h, generator=gen) * 0.1,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(kv_dim, h, generator=gen) * 0.1,
        "model.layers.0.self_attn.v_proj.bias": torch.randn(kv_dim, generator=gen) * 0.1,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(h, num_heads * head_dim, generator=gen) * 0.1,
        "model.layers.0.self_attn.o_proj.bias": torch.randn(h, generator=gen) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, h, generator=gen) * 0.1,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, h, generator=gen) * 0.1,
        "model.layers.0.mlp.down_proj.weight": torch.randn(h, inter, generator=gen) * 0.1,
    }
    dec_unit = LayerUnit(index=1, name="model.layers.0", kind="decoder")

    # Finding #4: block_size > head_dim must fail fast
    with pytest.raises(ValueError, match="head_dim=32.*block_size=64|block_size=64.*head_dim=32"):
        apply_unit_rotation(
            dec_unit,
            dec_weights,
            calib_inputs=None,
            cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=64),
            head_dim=head_dim,
        )

    # Finding #2 & #4: default block_size with head_dim=32 bounds R2 and emits R3 post_rope_qk
    res_local = apply_unit_rotation(
        dec_unit,
        dec_weights,
        calib_inputs=None,
        cfg=TransformConfig(method="quarot", scope="unit_local", block_size=None, seed=13),
        head_dim=head_dim,
    )
    r3_entries = [t for t in res_local.online_transforms if t.get("role") == "R3"]
    assert len(r3_entries) == 1
    assert r3_entries[0]["location"] == "post_rope_qk"
    assert r3_entries[0]["scope"] == "unit_local"
    assert r3_entries[0]["block_size"] == head_dim

    r2_fused = [r for r in res_local.fused_records if r.get("role") == "R2"]
    assert all(r["block_size"] == head_dim for r in r2_fused)

    # GQA repeat_kv invariance for R2 with num_kv_heads=2, num_heads=4, head_dim=32
    x = torch.randn(8, h, generator=gen)
    def gqa_vo(w: dict[str, torch.Tensor]) -> torch.Tensor:
        v = F.linear(x, w["model.layers.0.self_attn.v_proj.weight"], w["model.layers.0.self_attn.v_proj.bias"])
        v_rep = v.view(8, num_kv_heads, head_dim).repeat_interleave(num_heads // num_kv_heads, dim=1).reshape(8, -1)
        return F.linear(v_rep, w["model.layers.0.self_attn.o_proj.weight"], w["model.layers.0.self_attn.o_proj.bias"])

    assert torch.allclose(gqa_vo(res_local.weights), gqa_vo(dec_weights), atol=1e-4)

    # R3 invariance on post-RoPE Q and K
    q_rope = F.linear(x, dec_weights["model.layers.0.self_attn.q_proj.weight"]).view(8, num_heads, head_dim)
    k_rope = F.linear(x, dec_weights["model.layers.0.self_attn.k_proj.weight"]).view(8, num_kv_heads, head_dim)
    q_r3 = apply_block_hadamard(q_rope, block_size=r3_entries[0]["block_size"], seed=r3_entries[0]["sign_seed"])
    k_r3 = apply_block_hadamard(k_rope, block_size=r3_entries[0]["block_size"], seed=r3_entries[0]["sign_seed"])
    k_rep = k_rope.repeat_interleave(num_heads // num_kv_heads, dim=1)
    k_r3_rep = k_r3.repeat_interleave(num_heads // num_kv_heads, dim=1)
    assert torch.allclose(
        torch.einsum("nhd,nhd->nh", q_r3, k_r3_rep),
        torch.einsum("nhd,nhd->nh", q_rope, k_rep),
        atol=1e-4,
    )

    # R4 numerical invariance (x @ R4) @ (W_down @ R4).T == x @ W_down.T
    x_inter = torch.randn(8, inter, generator=gen)
    r4_entry = next(t for t in res_local.online_transforms if t.get("role") == "R4")
    x_inter_r4 = apply_block_hadamard(x_inter, block_size=r4_entry["block_size"], seed=r4_entry["sign_seed"])
    y_r4 = x_inter_r4 @ res_local.weights["model.layers.0.mlp.down_proj.weight"].T
    y_fp_down = x_inter @ dec_weights["model.layers.0.mlp.down_proj.weight"].T
    assert torch.allclose(y_r4, y_fp_down, atol=1e-4)

    # Finding #5: R4 SpinQuant computes SwiGLU intermediate activations from hidden_size calib_inputs
    res_sq = apply_unit_rotation(
        dec_unit,
        dec_weights,
        calib_inputs=x,
        cfg=TransformConfig(method="spinquant", scope="unit_local", block_size=32, steps=15, lr=5e-2),
        head_dim=head_dim,
    )
    r4_sq = next(t for t in res_sq.online_transforms if t.get("role") == "R4")
    assert r4_sq["type"] == "orthogonal"
    r4_mat = res_sq.weights[r4_sq["weight_key"]]
    assert r4_mat.shape == (inter, inter)
    assert (r4_mat.T @ r4_mat - torch.eye(inter)).abs().max().item() < 1e-4
    assert torch.allclose(
        (x_inter @ r4_mat) @ res_sq.weights["model.layers.0.mlp.down_proj.weight"].T,
        y_fp_down,
        atol=1e-4,
    )

    # Mismatched SpinQuant R4 without gate_proj/up_proj raises ValueError
    with pytest.raises(ValueError, match="gate_proj/up_proj"):
        apply_unit_rotation(
            dec_unit,
            {"model.layers.0.mlp.down_proj.weight": dec_weights["model.layers.0.mlp.down_proj.weight"]},
            calib_inputs=x,
            cfg=TransformConfig(method="spinquant", scope="unit_local", block_size=32, steps=5),
        )

    # Finding #6: offline_only refuses non-fusable R4 & untied lm_head; online_only pairs both sides
    with pytest.raises(ValueError, match="offline_only"):
        apply_unit_rotation(
            dec_unit,
            {"model.layers.0.mlp.down_proj.weight": dec_weights["model.layers.0.mlp.down_proj.weight"]},
            calib_inputs=None,
            cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="offline_only"),
        )

    untied_lm = LayerUnit(index=6, name="lm_head", kind="lm_head", tied_to=None)
    lm_w = torch.randn(16, h, generator=gen)
    with pytest.raises(ValueError, match="offline_only"):
        apply_unit_rotation(
            untied_lm,
            {"lm_head.weight": lm_w},
            calib_inputs=None,
            cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="offline_only"),
        )

    res_lm_on = apply_unit_rotation(
        untied_lm,
        {"lm_head.weight": lm_w},
        calib_inputs=x,
        cfg=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="online_only"),
    )
    x_lm_on = apply_block_hadamard(x, block_size=32, seed=res_lm_on.online_transforms[0]["sign_seed"])
    assert torch.allclose(x_lm_on @ res_lm_on.weights["lm_head.weight"].T, x @ lm_w.T, atol=1e-4)

    # R2 online_only keeps v_proj/o_proj weights untouched and emits paired output(inverse=False)+input(inverse=True)
    r2_only_weights = {
        "model.layers.0.self_attn.v_proj.weight": dec_weights["model.layers.0.self_attn.v_proj.weight"],
        "model.layers.0.self_attn.o_proj.weight": dec_weights["model.layers.0.self_attn.o_proj.weight"],
    }
    res_r2_on = apply_unit_rotation(
        dec_unit,
        r2_only_weights,
        calib_inputs=None,
        cfg=TransformConfig(method="quarot", scope="unit_local", block_size=32, mode="online_only"),
        head_dim=head_dim,
    )
    assert torch.equal(
        res_r2_on.weights["model.layers.0.self_attn.v_proj.weight"],
        r2_only_weights["model.layers.0.self_attn.v_proj.weight"],
    )
    assert torch.equal(
        res_r2_on.weights["model.layers.0.self_attn.o_proj.weight"],
        r2_only_weights["model.layers.0.self_attn.o_proj.weight"],
    )
    r2_by_loc = {t["location"]: t for t in res_r2_on.online_transforms if t.get("role") == "R2"}
    assert set(r2_by_loc) == {"output", "input"}
    assert r2_by_loc["output"]["inverse"] is False
    assert r2_by_loc["input"]["inverse"] is True

    # Seeded QuaRot R2 online roundtrip equivalence: H @ H.T == I (while H @ H != I)
    v_test = torch.randn(4, kv_dim, generator=gen)
    v_out = apply_block_hadamard(
        v_test,
        block_size=r2_by_loc["output"]["block_size"],
        seed=r2_by_loc["output"]["sign_seed"],
        inverse=r2_by_loc["output"]["inverse"],
    )
    v_restored = apply_block_hadamard(
        v_out,
        block_size=r2_by_loc["input"]["block_size"],
        seed=r2_by_loc["input"]["sign_seed"],
        inverse=r2_by_loc["input"]["inverse"],
    )
    assert torch.allclose(v_restored, v_test, atol=1e-4)

    # Fix Round 2 #1: R3 caps default block_size <= 128 when head_dim=None and cfg.block_size=None
    large_qk = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(512, 512, generator=gen) * 0.05,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(512, 512, generator=gen) * 0.05,
    }
    res_r3_large = apply_unit_rotation(
        dec_unit,
        large_qk,
        calib_inputs=None,
        cfg=TransformConfig(method="quarot", scope="unit_local", block_size=None),
        head_dim=None,
    )
    r3_large = next(t for t in res_r3_large.online_transforms if t.get("role") == "R3")
    assert r3_large["block_size"] <= 128


def test_stage0_r1_rejects_online_only_and_spinquant() -> None:
    unit = LayerUnit(index=0, name="model.layers.0", kind="decoder")
    weights = {"model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32)}
    with pytest.raises(ValueError, match="online_only"):
        apply_unit_rotation(
            unit,
            weights,
            calib_inputs=None,
            cfg=TransformConfig(method="hadamard", scope="stage0_global", block_size=16, mode="online_only"),
        )
    with pytest.raises(ValueError, match="spinquant"):
        apply_unit_rotation(
            unit,
            weights,
            calib_inputs=torch.randn(2, 32),
            cfg=TransformConfig(method="spinquant", scope="stage0_global", block_size=16, mode="offline_only"),
        )
