# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image's nearest-training-grid schedule with FastVideo's Euler step."""

import torch

from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler


class MOSSImageScheduler(FlowMatchEulerDiscreteScheduler):

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, training_shift: float = 1.0, **kwargs):
        super().__init__(num_train_timesteps=num_train_timesteps, shift=shift, **kwargs)
        self.register_to_config(training_shift=training_shift)

    def set_timesteps(self, num_inference_steps: int = 50, device: str | torch.device | None = None) -> None:
        total = self.config.num_train_timesteps
        if num_inference_steps < 1 or self.shift <= 0 or self.config.training_shift <= 0:
            raise ValueError("MOSS-Image requires positive step counts and flow shifts")

        def grid(count: int, shift: float) -> torch.Tensor:
            values = torch.linspace(1, shift / (total + shift - 1), count, dtype=torch.float32, device="cpu")
            return shift * values / (1 + (shift - 1) * values)

        # The release snaps shifted sigmas to the nearest training noise level, breaking ties downward.
        target = grid(num_inference_steps, self.shift)
        training = grid(total, self.config.training_shift).flip(0)
        right = torch.searchsorted(training, target).clamp(max=total - 1)
        left = (right - 1).clamp(min=0)
        nearest = torch.where((target - training[left]).abs() <= (training[right] - target).abs(), left, right)
        sigmas = torch.unique_consecutive(training[nearest]).to(device)
        # Calling the base set_timesteps here would shift a second time.
        self.num_inference_steps = len(sigmas)
        self.timesteps = sigmas * total
        self.sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
        self._step_index = None
        self.set_begin_index(0)


EntryClass = MOSSImageScheduler
