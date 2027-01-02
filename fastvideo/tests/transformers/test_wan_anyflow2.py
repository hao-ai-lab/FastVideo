# SPDX-License-Identifier: Apache-2.0
"""Unit, golden-coefficient, and tiny-transformer wiring tests for AnyFlow 2.0."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import fastvideo.distributed.communication_op as communication_op
import fastvideo.envs as envs
import fastvideo.models.wan.transformer as wan_transformer_mod
from fastvideo.forward_context import set_forward_context
from fastvideo.models.wan.anyflow2_head import AnyFlow2CurvatureHead
from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
from fastvideo.models.wan.transformer import (
    WanTransformer3DModel,
    WanTransformerBlock_VSA,
)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_tiny_wan_config(num_horizon_basis: int = 8) -> WanVideoConfig:
    arch = WanVideoArchConfig(
        num_attention_heads=2,
        attention_head_dim=24,
        num_layers=1,
        ffn_dim=64,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        patch_size=(1, 2, 2),
        num_horizon_basis=num_horizon_basis,
        horizon_basis_shift=10.0,
        horizon_num_train_timesteps=1000,
    )
    return WanVideoConfig(arch_config=arch)


def test_curvature_head_coefficients_sum_to_one() -> None:
    dev = _device()
    base = nn.Linear(32, 16, device=dev)
    for shift in (1.0, 5.0, 10.0):
        head = AnyFlow2CurvatureHead(base, num_horizon_basis=128, shift=shift)
        t = torch.tensor([[[1000.0]], [[750.0]], [[300.0]]], device=dev)
        r = torch.tensor([[[750.0]], [[300.0]], [[0.0]]], device=dev)
        coeffs = head._coefficients(t, r)
        assert coeffs.shape == (3, 1, 1, 128)
        assert torch.allclose(coeffs.sum(dim=-1), torch.ones_like(coeffs.sum(dim=-1)), atol=1e-5)
        assert torch.all(coeffs >= -1e-6)


def test_curvature_head_fixed_golden_coefficients() -> None:
    """Verify exact basis-integral values against closed-form and quadrature goldens."""
    dev = _device()
    base = nn.Linear(8, 4, device=dev)

    # shift=1.0, K=5, [t=800, r=200] -> uniform u in [0.2, 0.8] over centers {0, .25, .5, .75, 1}.
    # Exact analytic rational values: [1/120, 17/60, 5/12, 17/60, 1/120].
    head_s1 = AnyFlow2CurvatureHead(base, num_horizon_basis=5, shift=1.0)
    coeffs_s1 = head_s1._coefficients(
        torch.tensor([[[800.0]]], device=dev),
        torch.tensor([[[200.0]]], device=dev),
    )[0, 0, 0]
    expected_s1 = torch.tensor(
        [1.0 / 120.0, 17.0 / 60.0, 5.0 / 12.0, 17.0 / 60.0, 1.0 / 120.0],
        device=dev,
        dtype=torch.float32,
    )
    assert torch.allclose(coeffs_s1, expected_s1, atol=1e-6, rtol=1e-6)

    # shift=10.0, K=5, intervals [1000, 600] and [750, 250] verified against 200k-pt
    # trapezoid quadrature over d(sigma), plus degenerate point limit t == r == 750
    # where sigma=0.75 -> raw=3/13 -> u=10/13 -> exact weights [0, 0, 0, 12/13, 1/13].
    head_s10 = AnyFlow2CurvatureHead(base, num_horizon_basis=5, shift=10.0)
    t = torch.tensor([[[1000.0]], [[750.0]], [[750.0]]], device=dev)
    r = torch.tensor([[[600.0]], [[250.0]], [[750.0]]], device=dev)
    coeffs_s10 = head_s10._coefficients(t, r)[:, 0, 0]
    expected_s10 = torch.tensor(
        [
            [0.0369040, 0.1087068, 0.2261091, 0.5136211, 0.1146590],
            [0.0, 0.0, 0.0, 0.4138645, 0.5861355],
            [0.0, 0.0, 0.0, 12.0 / 13.0, 1.0 / 13.0],
        ],
        device=dev,
        dtype=torch.float32,
    )
    assert torch.allclose(coeffs_s10, expected_s10, atol=1e-6, rtol=1e-6)


def test_curvature_head_distinct_bases_and_multiquery_numerical_parity() -> None:
    dev = _device()
    torch.manual_seed(0)
    base = nn.Linear(64, 32, device=dev, dtype=torch.float32)
    head = AnyFlow2CurvatureHead(base, num_horizon_basis=16, shift=10.0)
    # Use distinct per-basis weights so basis weighting errors cannot cancel out
    with torch.no_grad():
        head.basis_proj.weight.normal_(mean=0.0, std=0.05)
        head.basis_proj.bias.normal_(mean=0.0, std=0.05)

    h = torch.randn(2, 20, 64, device=dev)
    t_1d = torch.tensor([1000.0, 600.0], device=dev)
    r_1d = torch.tensor([600.0, 0.0], device=dev)

    y_1d = head(h, timestep=t_1d, r_timestep=r_1d)
    y_2d = head(h, timestep=t_1d[:, None], r_timestep=r_1d[:, None])
    assert y_1d.shape == (2, 20, 32)
    assert torch.allclose(y_1d, y_2d, atol=0.0, rtol=0.0)

    # Multi-query [B, F, Q] must match independent single-query calls numerically
    qt = torch.tensor([[[1000.0, 800.0]], [[600.0, 300.0]]], device=dev)
    qr = torch.tensor([[[800.0, 0.0]], [[300.0, 0.0]]], device=dev)
    y_mq = head(
        h,
        timestep=t_1d[:, None],
        r_timestep=r_1d[:, None],
        query_timesteps=qt,
        query_r_timesteps=qr,
    )
    assert y_mq.shape == (2, 2, 20, 32)
    y_q0 = head(h, timestep=qt[:, :, 0], r_timestep=qr[:, :, 0])
    y_q1 = head(h, timestep=qt[:, :, 1], r_timestep=qr[:, :, 1])
    assert torch.allclose(y_mq[:, 0], y_q0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_mq[:, 1], y_q1, atol=1e-5, rtol=1e-5)

    # Token-wise 2D conditioning [B, N] must not collide with frame-wise 3D queries [B, F, Q]
    # where F > 1 and F != N (e.g., N=20, F=2, Q=2).
    t_tok = t_1d[:, None].expand(2, 20)
    r_tok = r_1d[:, None].expand(2, 20)
    qt_f2 = torch.tensor(
        [[[1000.0, 800.0], [900.0, 400.0]], [[600.0, 300.0], [500.0, 100.0]]],
        device=dev,
    )
    qr_f2 = torch.tensor(
        [[[800.0, 0.0], [400.0, 0.0]], [[300.0, 0.0], [100.0, 0.0]]],
        device=dev,
    )
    y_mq_tok = head(
        h,
        timestep=t_tok,
        r_timestep=r_tok,
        query_timesteps=qt_f2,
        query_r_timesteps=qr_f2,
    )
    assert y_mq_tok.shape == (2, 2, 20, 32)
    y_f2_q0 = head(h, timestep=qt_f2[:, :, 0], r_timestep=qr_f2[:, :, 0])
    y_f2_q1 = head(h, timestep=qt_f2[:, :, 1], r_timestep=qr_f2[:, :, 1])
    assert torch.allclose(y_mq_tok[:, 0], y_f2_q0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_mq_tok[:, 1], y_f2_q1, atol=1e-5, rtol=1e-5)

    # Providing only one of query_timesteps / query_r_timesteps must fail loudly
    with pytest.raises(ValueError, match="both be provided"):
        head(h, timestep=t_1d, r_timestep=r_1d, query_r_timesteps=qr)
    with pytest.raises(ValueError, match="both be provided"):
        head(h, timestep=t_1d, r_timestep=r_1d, query_timesteps=qt)


def test_curvature_head_state_dict_backwards_compat() -> None:
    dev = _device()
    base = nn.Linear(32, 16, device=dev)
    head = AnyFlow2CurvatureHead(base, num_horizon_basis=8, shift=10.0)
    info = head.load_state_dict(base.state_dict(), strict=True)
    assert len(info.missing_keys) == 0 and len(info.unexpected_keys) == 0
    assert torch.allclose(head.basis_proj.weight[:16], base.weight)
    assert torch.allclose(head.basis_proj.weight[-16:], base.weight)

    # When both native basis_proj.* and base weight/bias exist, native wins cleanly
    native_weight = torch.randn_like(head.basis_proj.weight)
    native_bias = torch.randn_like(head.basis_proj.bias)
    mixed_sd = {
        "weight": base.weight.clone(),
        "bias": base.bias.clone(),
        "basis_proj.weight": native_weight.clone(),
        "basis_proj.bias": native_bias.clone(),
    }
    info_mixed = head.load_state_dict(mixed_sd, strict=True)
    assert len(info_mixed.missing_keys) == 0 and len(info_mixed.unexpected_keys) == 0
    assert torch.allclose(head.basis_proj.weight, native_weight)
    assert torch.allclose(head.basis_proj.bias, native_bias)


def _init_deterministic_weights(model: nn.Module, seed: int = 0) -> None:
    """Fill FastVideo layers (some allocate via torch.empty) with finite weights."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.02)


@pytest.mark.usefixtures("distributed_setup")
def test_tiny_wan_transformer_anyflow2_wiring_and_multiquery_unpatchify(
    env_overrides,
) -> None:
    """Exercise WanTransformer3DModel AnyFlow2 head wiring, frame-wise expand, and 4D unpatchify."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    torch.manual_seed(0)

    dev = _device()
    cfg = _make_tiny_wan_config(num_horizon_basis=6)
    model = WanTransformer3DModel(config=cfg, hf_config={}).eval()
    _init_deterministic_weights(model, seed=0)
    assert isinstance(model.proj_out, AnyFlow2CurvatureHead)
    # Give each basis distinct weights so head weighting and unpatchify are non-trivial
    with torch.no_grad():
        model.proj_out.basis_proj.weight.normal_(mean=0.0, std=0.05)
        model.proj_out.basis_proj.bias.normal_(mean=0.0, std=0.05)
    model = model.to(dev)

    B, C, F, H, W = 1, 4, 2, 4, 4
    x = torch.randn(B, C, F, H, W, device=dev, dtype=torch.float32)
    text = torch.randn(B, 3, 16, device=dev, dtype=torch.float32)
    forward_batch = ForwardBatch(data_type="dummy")

    with torch.inference_mode(), set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=forward_batch
    ):
        t_1d = torch.tensor([900.0], device=dev)
        r_1d = torch.tensor([500.0], device=dev)
        out_1d = model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t_1d,
            r_timestep=r_1d,
        )
        assert out_1d.shape == (B, C, F, H, W)
        assert torch.isfinite(out_1d).all()

        t_2d = torch.tensor([[900.0, 700.0]], device=dev)
        r_2d = torch.tensor([[500.0, 200.0]], device=dev)
        out_2d = model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t_2d,
            r_timestep=r_2d,
        )
        assert out_2d.shape == (B, C, F, H, W)
        assert torch.isfinite(out_2d).all()

        qt = torch.tensor([[[900.0, 900.0], [700.0, 700.0]]], device=dev)
        qr = torch.tensor([[[500.0, 300.0], [200.0, 0.0]]], device=dev)
        out_mq = model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t_2d,
            r_timestep=r_2d,
            query_timesteps=qt,
            query_r_timesteps=qr,
        )
        assert out_mq.shape == (B, 2, C, F, H, W)
        assert torch.isfinite(out_mq).all()
        assert torch.allclose(out_mq[:, 0], out_2d, atol=1e-5, rtol=1e-5)

        out_q1 = model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t_2d,
            r_timestep=qr[:, :, 1],
        )
        assert torch.allclose(out_mq[:, 1], out_q1, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(out_mq[:, 0], out_mq[:, 1], atol=1e-4)

        x_b2 = torch.randn(2, C, F, H, W, device=dev, dtype=torch.float32)
        text_b2 = torch.randn(2, 3, 16, device=dev, dtype=torch.float32)
        t_b2 = torch.tensor([[900.0, 700.0], [600.0, 300.0]], device=dev)
        r_b2 = torch.tensor([[500.0, 200.0], [200.0, 0.0]], device=dev)
        out_b2 = model(
            hidden_states=x_b2,
            encoder_hidden_states=text_b2,
            timestep=t_b2,
            r_timestep=r_b2,
        )
        assert out_b2.shape == (2, C, F, H, W)
        assert torch.isfinite(out_b2).all()
        for b in range(2):
            out_single = model(
                hidden_states=x_b2[b : b + 1],
                encoder_hidden_states=text_b2[b : b + 1],
                timestep=t_b2[b : b + 1],
                r_timestep=r_b2[b : b + 1],
            )
            assert torch.allclose(out_b2[b : b + 1], out_single, atol=1e-5, rtol=1e-5)

        qt_b2 = torch.stack([t_b2, t_b2], dim=-1)
        qr_b2 = torch.stack([r_b2, torch.zeros_like(r_b2)], dim=-1)
        out_mq_b2 = model(
            hidden_states=x_b2,
            encoder_hidden_states=text_b2,
            timestep=t_b2,
            r_timestep=r_b2,
            query_timesteps=qt_b2,
            query_r_timesteps=qr_b2,
        )
        assert out_mq_b2.shape == (2, 2, C, F, H, W)
        assert torch.allclose(out_mq_b2[:, 0], out_b2, atol=1e-5, rtol=1e-5)


@pytest.mark.usefixtures("distributed_setup")
def test_wan_vsa_block_4d_modulation_parity(env_overrides) -> None:
    """WanTransformerBlock_VSA must handle 4-D [B, S, 6, D] frame-wise/token-wise modulation."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    torch.manual_seed(0)

    dev = _device()
    dim = 48
    num_heads = 2
    head_dim = dim // num_heads
    seq_len = 8

    block = WanTransformerBlock_VSA(
        dim=dim,
        ffn_dim=64,
        num_heads=num_heads,
        cross_attn_norm=True,
        supported_attention_backends=WanTransformer3DModel._supported_attention_backends,
    ).eval()
    _init_deterministic_weights(block, seed=7)
    block = block.to(dev)

    # Stub VSA self-attention to a pointwise op so tests run on CPU and CUDA without VSA kernels
    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _pointwise_vsa_attn(q, k, v, original_seq_len, freqs_cis=None, gate_compress=None):
        seen_shapes.append((tuple(v.shape), tuple(gate_compress.shape)))
        return v, None

    block.attn1.forward = _pointwise_vsa_attn  # type: ignore[method-assign]

    x = torch.randn(1, seq_len, dim, device=dev, dtype=torch.float32)
    ctx = torch.randn(1, 3, dim, device=dev, dtype=torch.float32)
    freqs_cis = (
        torch.ones(seq_len, head_dim // 2, device=dev, dtype=torch.float32),
        torch.zeros(seq_len, head_dim // 2, device=dev, dtype=torch.float32),
    )

    temb_3d = torch.randn(1, 6, dim, device=dev, dtype=torch.float32) * 0.1
    temb_4d = temb_3d.unsqueeze(1).expand(1, seq_len, 6, dim).contiguous()

    forward_batch = ForwardBatch(data_type="dummy")
    with torch.inference_mode(), set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=forward_batch
    ):
        out_3d = block(x, ctx, temb_3d, freqs_cis, original_seq_len=seq_len)
        out_4d = block(x, ctx, temb_4d, freqs_cis, original_seq_len=seq_len)

        assert out_3d.shape == (1, seq_len, dim)
        assert out_4d.shape == (1, seq_len, dim)
        assert torch.isfinite(out_4d).all()
        assert torch.allclose(out_4d, out_3d, atol=1e-5, rtol=1e-5)
        assert seen_shapes[-1] == ((1, seq_len, num_heads, head_dim), (1, seq_len, num_heads, head_dim))

        # Perturb a single token's 4-D modulation; with pointwise self-attention and
        # token-independent cross-attention, only that token's output must change.
        temb_4d_perturbed = temb_4d.clone()
        temb_4d_perturbed[:, 3] += 0.5
        out_perturbed = block(x, ctx, temb_4d_perturbed, freqs_cis, original_seq_len=seq_len)
        assert torch.isfinite(out_perturbed).all()
        assert not torch.allclose(out_perturbed[:, 3], out_4d[:, 3], atol=1e-4)
        other_idx = [i for i in range(seq_len) if i != 3]
        assert torch.allclose(out_perturbed[:, other_idx], out_4d[:, other_idx], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ts_mode", ("frame_wise", "token_wise"))
@pytest.mark.usefixtures("distributed_setup")
def test_tiny_wan_transformer_anyflow2_sp_sharding_and_padding(
    monkeypatch,
    env_overrides,
    ts_mode: str,
) -> None:
    """Verify SP>1 sharding & padding for 2-D timesteps (non-divisible seq_len=8, SP=3)."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    torch.manual_seed(0)

    dev = _device()
    cfg = _make_tiny_wan_config(num_horizon_basis=6)
    model = WanTransformer3DModel(config=cfg, hf_config={}).eval()
    _init_deterministic_weights(model, seed=11)
    with torch.no_grad():
        model.proj_out.basis_proj.weight.normal_(mean=0.0, std=0.05)
        model.proj_out.basis_proj.bias.normal_(mean=0.0, std=0.05)
    model = model.to(dev)

    # Make self-attention pointwise so single-rank shards match global attention exactly
    model.blocks[0].attn1.forward = lambda q, k, v, original_seq_len, freqs_cis=None: (v, None)  # type: ignore[method-assign]

    B, C, F, H, W = 1, 4, 2, 4, 4  # post-patch tokens = 2 * 2 * 2 = 8
    original_seq_len = 8
    sp_world_size = 3  # padded_seq_len = 9, local_seq_len = 3 (1 trailing pad token on rank 2)
    local_seq_len = 3

    x = torch.randn(B, C, F, H, W, device=dev, dtype=torch.float32)
    text = torch.randn(B, 3, 16, device=dev, dtype=torch.float32)
    if ts_mode == "frame_wise":
        t_in = torch.tensor([[900.0, 500.0]], device=dev)
        r_in = torch.tensor([[500.0, 100.0]], device=dev)
    else:
        t_in = torch.tensor([[900.0, 850.0, 800.0, 750.0, 500.0, 450.0, 400.0, 350.0]], device=dev)
        r_in = torch.tensor([[500.0, 450.0, 400.0, 350.0, 100.0, 80.0, 50.0, 0.0]], device=dev)

    forward_batch = ForwardBatch(data_type="dummy")

    ref_captured: dict[str, torch.Tensor] = {}
    orig_block_forward = model.blocks[0].forward
    orig_norm_out_forward = model.norm_out.forward

    def _capture_block(hidden_states, encoder_hidden_states, temb, freqs_cis, orig_len):
        ref_captured["hidden_states"] = hidden_states.detach().clone()
        ref_captured["temb"] = temb.detach().clone()
        return orig_block_forward(hidden_states, encoder_hidden_states, temb, freqs_cis, orig_len)

    def _capture_ref_norm_out(hidden_states, shift, scale):
        ref_captured["shift"] = shift.detach().clone()
        ref_captured["scale"] = scale.detach().clone()
        return orig_norm_out_forward(hidden_states, shift, scale)

    monkeypatch.setattr(model.blocks[0], "forward", _capture_block)
    monkeypatch.setattr(model.norm_out, "forward", _capture_ref_norm_out)
    with torch.inference_mode(), set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=forward_batch
    ):
        ref_out = model(hidden_states=x, encoder_hidden_states=text, timestep=t_in, r_timestep=r_in)

    assert ref_captured["hidden_states"].shape == (B, original_seq_len, cfg.arch_config.hidden_size)
    assert ref_captured["temb"].shape == (B, original_seq_len, 6, cfg.arch_config.hidden_size)
    assert torch.isfinite(ref_out).all()

    class _FakeSPGroup:
        def __init__(self, rank: int, world_size: int) -> None:
            self.rank = rank
            self.world_size = world_size
            self.gathered_shards: list[torch.Tensor] | None = None

        def shard(self, tensor: torch.Tensor, dim: int = 1, scale_grad: bool = True) -> torch.Tensor:
            return tensor.chunk(self.world_size, dim=dim)[self.rank].contiguous()

        def all_gather(self, tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
            if self.gathered_shards is not None:
                return torch.cat(self.gathered_shards, dim=dim)
            return torch.cat([tensor] * self.world_size, dim=dim)

    monkeypatch.setattr(communication_op, "get_sp_world_size", lambda: sp_world_size)
    monkeypatch.setattr(wan_transformer_mod, "get_sp_world_size", lambda: sp_world_size)

    rank_hidden_shards: list[torch.Tensor] = []
    rank_temb_shards: list[torch.Tensor] = []
    rank_norm_out_shards: list[torch.Tensor] = []
    rank_shift_shards: list[torch.Tensor] = []
    rank_scale_shards: list[torch.Tensor] = []

    for rank in range(sp_world_size):
        fake_group = _FakeSPGroup(rank=rank, world_size=sp_world_size)
        monkeypatch.setattr(communication_op, "get_sp_group", lambda g=fake_group: g)

        rank_rec: dict[str, torch.Tensor] = {}

        def _capture_rank_block(hidden_states, encoder_hidden_states, temb, freqs_cis, orig_len):
            rank_rec["hidden_states"] = hidden_states.detach().clone()
            rank_rec["temb"] = temb.detach().clone()
            return orig_block_forward(hidden_states, encoder_hidden_states, temb, freqs_cis, orig_len)

        def _capture_norm_out(hidden_states, shift, scale):
            rank_rec["shift"] = shift.detach().clone()
            rank_rec["scale"] = scale.detach().clone()
            out = orig_norm_out_forward(hidden_states, shift, scale)
            rank_rec["norm_out"] = out.detach().clone()
            return out

        monkeypatch.setattr(model.blocks[0], "forward", _capture_rank_block)
        monkeypatch.setattr(model.norm_out, "forward", _capture_norm_out)

        with torch.inference_mode(), set_forward_context(
            current_timestep=0, attn_metadata=None, forward_batch=forward_batch
        ):
            _ = model(hidden_states=x, encoder_hidden_states=text, timestep=t_in, r_timestep=r_in)

        assert rank_rec["hidden_states"].shape == (B, local_seq_len, cfg.arch_config.hidden_size)
        assert rank_rec["temb"].shape == (B, local_seq_len, 6, cfg.arch_config.hidden_size)
        assert rank_rec["shift"].shape == (B, local_seq_len, cfg.arch_config.hidden_size)
        assert rank_rec["scale"].shape == (B, local_seq_len, cfg.arch_config.hidden_size)

        rank_hidden_shards.append(rank_rec["hidden_states"])
        rank_temb_shards.append(rank_rec["temb"])
        rank_norm_out_shards.append(rank_rec["norm_out"])
        rank_shift_shards.append(rank_rec["shift"])
        rank_scale_shards.append(rank_rec["scale"])

    # Rank 2's trailing slot (index 2 -> global index 8) must be zero-padded for hidden & temb,
    # and norm_out shift/scale at the padded slot must equal the learned table entries (temb=0).
    assert torch.equal(rank_hidden_shards[2][:, 2], torch.zeros_like(rank_hidden_shards[2][:, 2]))
    assert torch.equal(rank_temb_shards[2][:, 2], torch.zeros_like(rank_temb_shards[2][:, 2]))
    assert torch.equal(rank_shift_shards[2][:, 2], model.scale_shift_table[:, 0])
    assert torch.equal(rank_scale_shards[2][:, 2], model.scale_shift_table[:, 1])

    # Reassembling and unpadding the 3 shards must match SP=1 exactly
    gathered_temb = torch.cat(rank_temb_shards, dim=1)[:, :original_seq_len]
    gathered_shift = torch.cat(rank_shift_shards, dim=1)[:, :original_seq_len]
    gathered_scale = torch.cat(rank_scale_shards, dim=1)[:, :original_seq_len]
    assert torch.equal(gathered_temb, ref_captured["temb"])
    assert torch.equal(gathered_shift, ref_captured["shift"])
    assert torch.equal(gathered_scale, ref_captured["scale"])
    if ts_mode == "frame_wise":
        # Frame 0 occupies tokens [0..3], frame 1 occupies tokens [4..7]
        assert torch.equal(rank_temb_shards[0][:, 0], rank_temb_shards[0][:, 1])
        assert torch.equal(rank_temb_shards[0][:, 0], rank_temb_shards[1][:, 0])
        assert torch.equal(rank_temb_shards[1][:, 1], rank_temb_shards[1][:, 2])
        assert torch.equal(rank_temb_shards[1][:, 1], rank_temb_shards[2][:, 0])
        assert not torch.equal(rank_temb_shards[0][:, 0], rank_temb_shards[1][:, 1])

    final_group = _FakeSPGroup(rank=0, world_size=sp_world_size)
    final_group.gathered_shards = rank_norm_out_shards
    monkeypatch.setattr(communication_op, "get_sp_group", lambda: final_group)
    monkeypatch.setattr(model.blocks[0], "forward", orig_block_forward)
    monkeypatch.setattr(model.norm_out, "forward", orig_norm_out_forward)

    with torch.inference_mode(), set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=forward_batch
    ):
        sp_out = model(hidden_states=x, encoder_hidden_states=text, timestep=t_in, r_timestep=r_in)

    assert sp_out.shape == ref_out.shape
    assert torch.allclose(sp_out, ref_out, atol=1e-5, rtol=1e-5)
