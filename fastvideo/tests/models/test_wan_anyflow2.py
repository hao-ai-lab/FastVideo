# SPDX-License-Identifier: Apache-2.0
"""Unit & parity tests for AnyFlow 2.0 support in FastVideo."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import (
    FlowMapEulerDiscreteScheduler,
)
from fastvideo.models.wan.anyflow2_head import AnyFlow2CurvatureHead


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_curvature_head_coefficients_sum_to_one():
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


def test_curvature_head_distinct_bases_and_multiquery_numerical_parity():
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


def test_curvature_head_state_dict_backwards_compat():
    dev = _device()
    base = nn.Linear(32, 16, device=dev)
    head = AnyFlow2CurvatureHead(base, num_horizon_basis=8, shift=10.0)
    info = head.load_state_dict(base.state_dict(), strict=True)
    assert len(info.missing_keys) == 0 and len(info.unexpected_keys) == 0
    assert torch.allclose(head.basis_proj.weight[:16], base.weight)
    assert torch.allclose(head.basis_proj.weight[-16:], base.weight)


def test_scheduler_anyflow2_final_step_scale_and_legacy_regression():
    sched = FlowMapEulerDiscreteScheduler(num_train_timesteps=1000, shift=10.0)
    sched.set_timesteps(num_inference_steps=4, final_step_scale=0.3)
    ts = sched.timesteps.tolist()
    assert len(ts) == 5
    assert abs(ts[0] - 1000.0) < 1e-3
    assert abs(ts[-1] - 0.0) < 1e-6
    expected_raw = [1.0, 1.0 - 1.0 / 3.3, 1.0 - 2.0 / 3.3, 1.0 - 3.0 / 3.3, 0.0]
    expected_ts = [1000.0 * (10.0 * s / (1.0 + 9.0 * s)) for s in expected_raw]
    for a, b in zip(ts, expected_ts):
        assert abs(a - b) < 1e-2, f"Mismatch {a} vs {b}"

    # Legacy default (final_step_scale=1.0) must match exact original linspace+shift
    sched.set_timesteps(num_inference_steps=4)
    legacy_ts = sched.apply_shift(torch.linspace(1.0, 0.0, 5)) * 1000.0
    assert torch.equal(sched.timesteps, legacy_ts)

    # Invalid final_step_scale must raise ValueError
    for bad_scale in (0.0, -0.3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="final_step_scale"):
            sched.set_timesteps(num_inference_steps=4, final_step_scale=bad_scale)
