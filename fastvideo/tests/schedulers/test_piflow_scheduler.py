# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for the pi-Flow schedule shared by Kandinsky 6, SR and S2V."""

import pytest
import torch

from fastvideo.models.schedulers.scheduling_piflow import PiflowScheduler


@pytest.mark.parametrize("shift,n_grid,last_timestep,expected_sample", [
    (5.0, 10, 142.8572540283203, 0.6785103678703308),
    (10.0, 5, 250.00018310546875, 0.7499538660049438),
])
def test_piflow_segment_walk_and_final_step(shift, n_grid, last_timestep, expected_sample):
    # Reference values from Diffusers PiflowScheduler with a half-length final segment.
    scheduler = PiflowScheduler(shift=shift, n_grid=n_grid, final_step_size_scale=0.5)
    scheduler.set_timesteps(16, device="cpu")

    # Repeated float32 subtraction differs from computing 1 - i * segment directly.
    assert scheduler.timesteps[-1].item() == last_timestep

    # A nonconstant grid detects shortening the policy segment to the rollout endpoint (eps).
    prediction = torch.arange(n_grid, dtype=torch.float32).reshape(1, n_grid)
    result = scheduler.step(prediction, scheduler.timesteps[-1], torch.ones(1, 1))
    torch.testing.assert_close(result.prev_sample, torch.tensor([[expected_sample]]), rtol=0, atol=1e-7)
