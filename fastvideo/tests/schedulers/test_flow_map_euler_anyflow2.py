# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AnyFlow 2.0 final-step scheduling in FlowMapEulerDiscreteScheduler."""

from __future__ import annotations

import pytest
import torch

from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import (
    FlowMapEulerDiscreteScheduler,
)


def test_scheduler_anyflow2_final_step_scale_and_legacy_regression() -> None:
    sched = FlowMapEulerDiscreteScheduler(num_train_timesteps=1000, shift=10.0)
    sched.set_timesteps(num_inference_steps=4, final_step_scale=0.3)
    ts = sched.timesteps.tolist()
    assert len(ts) == 5
    assert abs(ts[0] - 1000.0) < 1e-3
    assert abs(ts[-1] - 0.0) < 1e-6
    expected_raw = [1.0, 1.0 - 1.0 / 3.3, 1.0 - 2.0 / 3.3, 1.0 - 3.0 / 3.3, 0.0]
    expected_ts = [1000.0 * (10.0 * s / (1.0 + 9.0 * s)) for s in expected_raw]
    for a, b in zip(ts, expected_ts, strict=True):
        assert abs(a - b) < 1e-2, f"Mismatch {a} vs {b}"

    # Legacy default (final_step_scale=1.0) must match exact original linspace+shift
    sched.set_timesteps(num_inference_steps=4)
    legacy_ts = sched.apply_shift(torch.linspace(1.0, 0.0, 5)) * 1000.0
    assert torch.equal(sched.timesteps, legacy_ts)

    # Invalid final_step_scale must raise ValueError
    for bad_scale in (0.0, -0.3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="final_step_scale"):
            sched.set_timesteps(num_inference_steps=4, final_step_scale=bad_scale)
