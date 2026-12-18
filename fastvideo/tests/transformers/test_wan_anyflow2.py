# SPDX-License-Identifier: Apache-2.0
"""Unit, golden-coefficient, and tiny-transformer wiring tests for AnyFlow 2.0."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import fastvideo.envs as envs
from fastvideo.forward_context import set_forward_context
from fastvideo.models.wan.anyflow2_head import AnyFlow2CurvatureHead
from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
from fastvideo.models.wan.transformer import WanTransformer3DModel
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
        # 1. Single-query 1D timestep/r_timestep -> [B, C, F, H, W]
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

        # 2. Frame-wise 2D timestep [B, F] (exercises ts_seq_len != original_seq_len repeat path)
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

        # 3. Multi-query [B, F, Q] -> 4D head output -> unpatchified [B, Q, C, F, H, W]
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
        # Query 0 uses (t_2d, r_2d) -> must match single-query out_2d numerically
        assert torch.allclose(out_mq[:, 0], out_2d, atol=1e-5, rtol=1e-5)

        # Query 1 must match independent single-query call with qr[:, :, 1]
        out_q1 = model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t_2d,
            r_timestep=qr[:, :, 1],
        )
        assert torch.allclose(out_mq[:, 1], out_q1, atol=1e-5, rtol=1e-5)
        # Distinct basis weights + distinct r queries must produce distinct outputs
        assert not torch.allclose(out_mq[:, 0], out_mq[:, 1], atol=1e-4)
