# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the Triton-fused residual+norm+modulate inference path.

The fused path claims to replicate the eager rounding sequence exactly, with
the layer-norm reduction order as the only remaining difference. These tests
pin that claim: outputs must match eager to within a bf16 ulp everywhere, with
the overwhelming majority of elements bit-identical.
"""
import os

import pytest
import torch

from fastvideo.layers.layernorm import ScaleResidualLayerNormScaleShift
import fastvideo.envs as envs

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

B, S, H = 1, 9360, 1536  # the Wan2.1-T2V-1.3B sp2 shapes


@pytest.fixture(autouse=True)
def opt_into_fused_norm(env_overrides):
    env_overrides.enter_context(envs.FASTVIDEO_ENABLE_FUSED_NORM.override(True))


def _make_modules(elementwise_affine: bool, seed: int = 0):
    """One eager module and one fused module with identical weights."""
    torch.manual_seed(seed)
    kwargs = dict(
        norm_type="layer",
        eps=1e-6,
        elementwise_affine=elementwise_affine,
        dtype=torch.float32,
        compute_dtype=torch.float32,
    )
    eager = ScaleResidualLayerNormScaleShift(H, **kwargs).cuda()
    fused = ScaleResidualLayerNormScaleShift(H, fuse_inference=True, **kwargs).cuda()
    if elementwise_affine:
        with torch.no_grad():
            w = torch.randn(H) * 0.02 + 1.0
            bias = torch.randn(H) * 0.01
            for m in (eager, fused):
                m.norm.weight.copy_(w)
                m.norm.bias.copy_(bias)
    return eager, fused


def _inputs(stream_dtype: torch.dtype, seed: int = 1):
    torch.manual_seed(seed)
    residual = (torch.randn(B, S, H, device="cuda") * 3).to(stream_dtype)
    x = torch.randn(B, S, H, device="cuda").to(stream_dtype)
    return residual, x


def _assert_close_to_eager(fused_out, eager_out, stream_dtype, shift=None):
    """Fused must match eager to within the provable error bound.

    The fused kernel differs from eager only in reduction order, rsqrt, and FMA
    contraction -- all fp32-ulp effects on the *norm output*. After bf16
    rounding that is at most one bf16 step in xhat (bf16 has a 7-bit
    mantissa, so one step is 2^-7 of the local binade), which modulation then
    amplifies by |1 + scale|. Since xhat * (1 + scale) == y - shift, the bound
    on the final output is

        |f - e| <= 2^-7 * (|e - shift| + |e|) + 1e-6

    (one amplified xhat step plus one final-rounding step; the 1e-6 floor
    covers near-cancellation elements whose magnitude is below bf16
    resolution). Any structural defect -- wrong eps, missing bias, bad mean --
    violates this by orders of magnitude.
    """
    f = fused_out.float()
    e = eager_out.float()
    assert not torch.isnan(f).any()
    if stream_dtype == torch.bfloat16:
        sh = 0.0 if shift is None else shift.float()
        tol = 2**-7 * ((e - sh).abs() + e.abs()) + 1e-6
        bad = (f - e).abs() > tol
        assert not bad.any(), (f"{bad.sum().item()} elements exceed the ulp bound; "
                               f"max abs diff {(f - e).abs().max().item():.3e}")
        bit_equal = (fused_out.view(torch.int16) == eager_out.view(torch.int16)).float().mean().item()
        assert bit_equal > 0.999, f"only {bit_equal:.4%} of elements bit-identical"
    else:
        torch.testing.assert_close(f, e, rtol=1e-5, atol=1e-5)


@cuda_only
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float32])
def test_site2_gate_vector_norm_only(stream_dtype):
    """Wan post-self-attn: fp32 tensor gate, affine norm, no modulation."""
    eager, fused = _make_modules(elementwise_affine=True)
    residual, x = _inputs(stream_dtype)
    gate = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        e_mod, e_res = eager(residual, x, gate, None, None)
        f_mod, f_res = fused(residual, x, gate, None, None)

    # fused returns the stream dtype; eager promotes to fp32 -- compare after
    # the caller-side cast eager relies on.
    assert f_mod.dtype == stream_dtype and f_res.dtype == stream_dtype
    _assert_close_to_eager(f_mod, e_mod.to(stream_dtype), stream_dtype)
    _assert_close_to_eager(f_res, e_res.to(stream_dtype), stream_dtype)


@cuda_only
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float32])
def test_site3_scalar_gate_with_modulation(stream_dtype):
    """Wan post-cross-attn: gate==1, no-affine norm, scale/shift modulation."""
    eager, fused = _make_modules(elementwise_affine=False)
    residual, x = _inputs(stream_dtype, seed=2)
    shift = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)
    scale = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        e_mod, e_res = eager(residual, x, 1, shift, scale)
        f_mod, f_res = fused(residual, x, 1, shift, scale)

    assert f_mod.dtype == stream_dtype and f_res.dtype == stream_dtype
    _assert_close_to_eager(f_mod, e_mod.to(stream_dtype), stream_dtype, shift=shift)
    _assert_close_to_eager(f_res, e_res.to(stream_dtype), stream_dtype)


@cuda_only
def test_per_token_modulation():
    """ti2v-style per-token scale/shift ([B, S, H]) goes down the fused path."""
    eager, fused = _make_modules(elementwise_affine=False)
    residual, x = _inputs(torch.bfloat16, seed=3)
    shift = torch.randn(B, S, H, device="cuda", dtype=torch.float32)
    scale = torch.randn(B, S, H, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        e_mod, e_res = eager(residual, x, 1, shift, scale)
        f_mod, f_res = fused(residual, x, 1, shift, scale)

    _assert_close_to_eager(f_mod, e_mod.to(torch.bfloat16), torch.bfloat16, shift=shift)
    _assert_close_to_eager(f_res, e_res.to(torch.bfloat16), torch.bfloat16)


@cuda_only
def test_residual_out_feeds_next_site_bit_exactly():
    """Site-3 chaining: the bf16 residual the fused kernel emits must be
    bit-identical to eager's, because it feeds the next block's sum."""
    eager, fused = _make_modules(elementwise_affine=False)
    residual, x = _inputs(torch.bfloat16, seed=4)

    with torch.no_grad():
        _, e_res = eager(residual, x, 1, None, None)
        _, f_res = fused(residual, x, 1, None, None)

    # eager: bf16 + bf16 -> bf16 tensor; fused: fp32 sum rounded to bf16.
    # PyTorch's eager bf16 add also computes in fp32, so these must agree
    # bitwise -- no reduction is involved in the residual sum.
    assert torch.equal(e_res, f_res)


@cuda_only
def test_grad_enabled_falls_back_to_eager():
    """Training path must not touch the fused kernel (it has no backward)."""
    _, fused = _make_modules(elementwise_affine=True)
    residual, x = _inputs(torch.bfloat16, seed=5)
    gate = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)

    out, res = fused(residual, x, gate, None, None)
    # eager promotion produces fp32 outputs; the fused kernel would have
    # produced bf16. dtype is the witness for which path ran.
    assert out.dtype == torch.float32
    assert res.dtype == torch.float32


@cuda_only
def test_env_kill_switch(env_overrides):
    import fastvideo.envs as envs
    env_overrides.enter_context(envs.FASTVIDEO_DISABLE_FUSED_NORM.override(True))
    _, fused = _make_modules(elementwise_affine=True)
    residual, x = _inputs(torch.bfloat16, seed=6)
    gate = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out, _ = fused(residual, x, gate, None, None)
    assert out.dtype == torch.float32  # eager promotion, not the fused bf16


@cuda_only
def test_fused_norm_requires_explicit_opt_in(env_overrides):
    env_overrides.enter_context(envs.FASTVIDEO_ENABLE_FUSED_NORM.override(False))
    eager, fused = _make_modules(elementwise_affine=True)
    residual, x = _inputs(torch.bfloat16, seed=6)
    gate = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        expected, expected_residual = eager(residual, x, gate, None, None)
        actual, actual_residual = fused(residual, x, gate, None, None)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert torch.equal(actual_residual, expected_residual)


@cuda_only
def test_mixed_none_still_raises():
    _, fused = _make_modules(elementwise_affine=True)
    residual, x = _inputs(torch.bfloat16, seed=7)
    with pytest.raises(ValueError):
        with torch.no_grad():
            fused(residual, x, 1, None, torch.randn(1, 1, H, device="cuda"))


@cuda_only
def test_default_module_never_fuses():
    """Existing users (fuse_inference unset) keep eager dtype semantics."""
    eager, _ = _make_modules(elementwise_affine=True)
    residual, x = _inputs(torch.bfloat16, seed=8)
    gate = torch.randn(1, 1, H, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        out, res = eager(residual, x, gate, None, None)
    assert out.dtype == torch.float32
    assert res.dtype == torch.float32


@cuda_only
@pytest.mark.parametrize("elementwise_affine", [False, True])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float32])
def test_rms_scale_residual_norm_scale_shift(elementwise_affine, stream_dtype):
    torch.manual_seed(20)
    kwargs = dict(norm_type="rms", eps=1e-6, elementwise_affine=elementwise_affine, dtype=torch.float32)
    eager = ScaleResidualLayerNormScaleShift(H, **kwargs).cuda()
    fused = ScaleResidualLayerNormScaleShift(H, fuse_inference=True, **kwargs).cuda()
    if elementwise_affine:
        with torch.no_grad():
            w = torch.randn(H, device="cuda") * 0.02 + 1.0
            for m in (eager, fused):
                m.norm.weight.copy_(w)
    residual, x = _inputs(stream_dtype, seed=21)
    gate = torch.randn(1, 1, H, device="cuda", dtype=stream_dtype)
    shift = torch.randn(1, 1, H, device="cuda", dtype=stream_dtype)
    scale = torch.randn(1, 1, H, device="cuda", dtype=stream_dtype)

    with torch.no_grad():
        e_mod, e_res = eager(residual, x, gate, shift, scale)
        f_mod, f_res = fused(residual, x, gate, shift, scale)

    assert f_mod.dtype == stream_dtype and f_res.dtype == stream_dtype
    if stream_dtype == torch.bfloat16:
        assert torch.equal(f_res, e_res.to(stream_dtype))
    _assert_close_to_eager(f_mod, e_mod.to(stream_dtype), stream_dtype, shift=shift)


@cuda_only
@pytest.mark.parametrize("per_token", [False, True])
def test_ltx2_functional_rmsnorm_primitives_match_eager(per_token):
    from fastvideo.layers import triton_fused_norm as tfn
    from fastvideo.models.dits.ltx2 import _functional_rms_norm

    torch.manual_seed(30)
    b, s, h = 1, 2048, 4096
    t_mod = s if per_token else 1
    x = torch.randn(b, s, h, device="cuda", dtype=torch.bfloat16)
    res = (torch.randn(b, s, h, device="cuda") * 2.0).to(torch.bfloat16)
    packed = (torch.randn(b, t_mod, 5, h, device="cuda") * 0.25).to(torch.bfloat16)
    sh1, sc1, gate, sh2, sc2 = packed.unbind(dim=2)

    with torch.no_grad():
        e_single = _functional_rms_norm(x, 1e-6) * (1 + sc1) + sh1
        f_single = tfn.fused_rmsnorm_mod(x, shift=sh1, scale=sc1, eps=1e-6)
        _assert_close_to_eager(f_single, e_single, torch.bfloat16, shift=sh1)

        e_res = res + x * gate
        e_mod = _functional_rms_norm(e_res, 1e-6) * (1 + sc1) + sh1
        f_mod, f_res = tfn.fused_residual_rmsnorm_mod(res, x, gate, shift=sh1, scale=sc1, eps=1e-6)
        assert torch.equal(f_res, e_res)
        _assert_close_to_eager(f_mod, e_mod, torch.bfloat16, shift=sh1)

        e_res_dual = res + x
        e_norm_dual = _functional_rms_norm(e_res_dual, 1e-6)
        e_m1 = e_norm_dual * (1 + sc1) + sh1
        e_m2 = e_norm_dual * (1 + sc2) + sh2
        f_m1, f_m2, f_res_dual = tfn.fused_residual_rmsnorm_dual_mod(res, x, 1, sh1, sc1, sh2, sc2, eps=1e-6)
        assert torch.equal(f_res_dual, e_res_dual)
        _assert_close_to_eager(f_m1, e_m1, torch.bfloat16, shift=sh1)
        _assert_close_to_eager(f_m2, e_m2, torch.bfloat16, shift=sh2)


def _make_ltx2_block_and_inputs(cross_attention_adaln: bool = False):
    from fastvideo.models.dits.ltx2 import (
        BasicAVTransformerBlock,
        LTXRopeType,
        TransformerArgs,
        TransformerConfig,
        adaln_embedding_coefficient,
    )

    torch.manual_seed(42)
    v_dim, a_dim = 256, 128
    v_heads, a_heads = 4, 4
    v_seq, a_seq, ctx_seq = 128, 32, 24
    v_cfg = TransformerConfig(
        dim=v_dim,
        heads=v_heads,
        d_head=v_dim // v_heads,
        context_dim=v_dim,
        cross_attention_adaln=cross_attention_adaln,
    )
    a_cfg = TransformerConfig(
        dim=a_dim,
        heads=a_heads,
        d_head=a_dim // a_heads,
        context_dim=a_dim,
        cross_attention_adaln=cross_attention_adaln,
    )
    block = BasicAVTransformerBlock(
        idx=0,
        video=v_cfg,
        audio=a_cfg,
        rope_type=LTXRopeType.INTERLEAVED,
        norm_eps=1e-6,
        use_distributed_attention=False,
        cross_attention_adaln=cross_attention_adaln,
    ).cuda().to(torch.bfloat16)
    with torch.no_grad():
        for name, p in block.named_parameters():
            if p.numel() == 0:
                continue
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            elif "norm" in name:
                p.fill_(1.0)
            else:
                p.zero_()

    n_ada = adaln_embedding_coefficient(cross_attention_adaln)
    v_pe = (
        torch.ones(1, 1, v_seq, v_dim // v_heads, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, 1, v_seq, v_dim // v_heads, device="cuda", dtype=torch.bfloat16),
    )
    a_pe = (
        torch.ones(1, 1, a_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, 1, a_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
    )
    ca_v_pe = (
        torch.ones(1, 1, v_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, 1, v_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
    )
    ca_a_pe = (
        torch.ones(1, 1, a_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, 1, a_seq, a_dim // a_heads, device="cuda", dtype=torch.bfloat16),
    )
    video_in = TransformerArgs(
        x=torch.randn(1, v_seq, v_dim, device="cuda", dtype=torch.bfloat16),
        context=torch.randn(1, ctx_seq, v_dim, device="cuda", dtype=torch.bfloat16),
        context_mask=None,
        timesteps=torch.randn(1, 1, n_ada * v_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        embedded_timestep=torch.randn(1, 1, v_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        positional_embeddings=v_pe,
        cross_positional_embeddings=ca_v_pe,
        cross_scale_shift_timestep=torch.randn(1, 1, 4 * v_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        cross_gate_timestep=torch.randn(1, 1, v_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        enabled=True,
        prompt_timestep=(torch.randn(1, 1, 2 * v_dim, device="cuda", dtype=torch.bfloat16) *
                         0.1 if cross_attention_adaln else None),
    )
    audio_in = TransformerArgs(
        x=torch.randn(1, a_seq, a_dim, device="cuda", dtype=torch.bfloat16),
        context=torch.randn(1, ctx_seq, a_dim, device="cuda", dtype=torch.bfloat16),
        context_mask=None,
        timesteps=torch.randn(1, 1, n_ada * a_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        embedded_timestep=torch.randn(1, 1, a_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        positional_embeddings=a_pe,
        cross_positional_embeddings=ca_a_pe,
        cross_scale_shift_timestep=torch.randn(1, 1, 4 * a_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        cross_gate_timestep=torch.randn(1, 1, a_dim, device="cuda", dtype=torch.bfloat16) * 0.1,
        enabled=True,
        prompt_timestep=(torch.randn(1, 1, 2 * a_dim, device="cuda", dtype=torch.bfloat16) *
                         0.1 if cross_attention_adaln else None),
    )
    return block, video_in, audio_in


@cuda_only
@pytest.mark.parametrize("cross_attention_adaln", [False, True])
@pytest.mark.parametrize("skip_cross_modal_attn", [False, True])
def test_ltx2_block_matches_unfused_forward(env_overrides, monkeypatch, cross_attention_adaln, skip_cross_modal_attn):
    from fastvideo.forward_context import set_forward_context
    from fastvideo.layers import triton_fused_norm as tfn

    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    block, video_in, audio_in = _make_ltx2_block_and_inputs(cross_attention_adaln=cross_attention_adaln)

    orig_launch = tfn._launch_fused_norm
    launches = []

    def counting_launch(*args, **kwargs):
        launches.append(1)
        return orig_launch(*args, **kwargs)

    monkeypatch.setattr(tfn, "_launch_fused_norm", counting_launch)

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        with envs.FASTVIDEO_ENABLE_FUSED_NORM.override(False):
            v_eager, a_eager = block(video_in, audio_in, skip_cross_modal_attn=skip_cross_modal_attn)
            assert len(launches) == 0
            v_off2, a_off2 = block(video_in, audio_in, skip_cross_modal_attn=skip_cross_modal_attn)
            assert torch.equal(v_eager.x, v_off2.x)
            assert torch.equal(a_eager.x, a_off2.x)

        with envs.FASTVIDEO_ENABLE_FUSED_NORM.override(True):
            v_fused, a_fused = block(video_in, audio_in, skip_cross_modal_attn=skip_cross_modal_attn)

    expected_launches = 6 if skip_cross_modal_attn else 8
    assert len(launches) == expected_launches
    torch.testing.assert_close(v_fused.x.float(), v_eager.x.float(), atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(a_fused.x.float(), a_eager.x.float(), atol=5e-2, rtol=2e-2)


@cuda_only
def test_ltx2_refine_stage_disables_triton_fusion_without_quack(env_overrides, monkeypatch):
    from types import SimpleNamespace
    from fastvideo.forward_context import set_forward_context
    from fastvideo.layers import triton_fused_norm as tfn
    from fastvideo.models.dits import ltx2

    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    env_overrides.enter_context(envs.FASTVIDEO_ENABLE_FUSED_NORM.override(True))
    monkeypatch.setattr(ltx2, "_quack_rmsnorm", None)
    block, video_in, audio_in = _make_ltx2_block_and_inputs()

    orig_launch = tfn._launch_fused_norm
    launches = []

    def counting_launch(*args, **kwargs):
        launches.append(1)
        return orig_launch(*args, **kwargs)

    monkeypatch.setattr(tfn, "_launch_fused_norm", counting_launch)

    refine_batch = SimpleNamespace(extra={"ltx2_fp4_stage_profile": "refine"})
    with torch.no_grad():
        with set_forward_context(current_timestep=0, attn_metadata=None, forward_batch=refine_batch):
            assert ltx2._in_ltx2_refine_stage()
            assert not ltx2._is_ltx2_refine_stage()
            block(video_in, audio_in)
        assert len(launches) == 0

        with set_forward_context(current_timestep=0, attn_metadata=None):
            block(video_in, audio_in)
        assert len(launches) == 8


@cuda_only
def test_fused_rmsnorm_supported_rejects_tensor_gate_without_residual():
    from fastvideo.layers import triton_fused_norm as tfn

    x = torch.ones(1, 4, 16, device="cuda", dtype=torch.bfloat16)
    gate = torch.ones(1, 1, 16, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        assert tfn.fused_rmsnorm_supported(x, residual=None, gate=1)
        assert not tfn.fused_rmsnorm_supported(x, residual=None, gate=gate)
