# SPDX-License-Identifier: Apache-2.0
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput

from fastvideo.logger import init_logger
from fastvideo.models.schedulers.base import BaseScheduler

logger = init_logger(__name__)


class SelfForcingFlowMatchSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


class SelfForcingFlowMatchScheduler(BaseScheduler, ConfigMixin, SchedulerMixin):
    config_name = "scheduler_config.json"
    order = 1

    @register_to_config
    def __init__(
        self,
        num_inference_steps=100,
        num_train_timesteps=1000,
        shift=3.0,
        sigma_max=1.0,
        sigma_min=0.003 / 1.002,
        inverse_timesteps=False,
        extra_one_step=False,
        reverse_sigmas=False,
        training=False,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.set_timesteps(num_inference_steps, training=training)

    def _nearest_ids(self, timestep: torch.Tensor, device: torch.device) -> torch.Tensor:
        t = timestep.flatten(0, 1) if timestep.ndim == 2 else (timestep.unsqueeze(0) if timestep.ndim == 0 else timestep)
        self.sigmas = self.sigmas.to(device)
        self.timesteps = self.timesteps.to(device)
        t = t.to(device)
        return torch.argmin((self.timesteps.unsqueeze(0) - t.unsqueeze(1)).abs(), dim=1)

    def set_timesteps(
        self,
        num_inference_steps=100,
        denoising_strength=1.0,
        training=False,
        return_dict=False,
        **kwargs,
    ):
        _ = (return_dict, kwargs)
        start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        grid = (
            torch.linspace(start, self.sigma_min, num_inference_steps + 1)[:-1]
            if self.extra_one_step
            else torch.linspace(start, self.sigma_min, num_inference_steps)
        )
        if self.inverse_timesteps:
            grid = torch.flip(grid, dims=[0])
        grid = self.shift * grid / (1 + (self.shift - 1) * grid)
        if self.reverse_sigmas:
            grid = 1 - grid
        self.sigmas = grid
        self.timesteps = grid * self.num_train_timesteps
        if training:
            bell = torch.exp(-2 * ((self.timesteps - num_inference_steps / 2) / num_inference_steps) ** 2)
            shifted = bell - bell.min()
            self.linear_timesteps_weights = shifted * (num_inference_steps / shifted.sum())

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: torch.FloatTensor,
        sample: torch.FloatTensor,
        to_final=False,
        return_dict=False,
        **kwargs,
    ):
        _ = kwargs
        t_ids = self._nearest_ids(timestep, model_output.device)
        sig = self.sigmas[t_ids].reshape(-1, 1, 1, 1)
        if to_final or (t_ids + 1 >= len(self.timesteps)).any():
            sig_next = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            sig_next = self.sigmas[t_ids + 1].reshape(-1, 1, 1, 1)
        prev = sample + model_output * (sig_next - sig)
        if return_dict:
            return SelfForcingFlowMatchSchedulerOutput(prev_sample=prev)
        return (prev,)

    @staticmethod
    def calculate_alpha_beta_high(sigma, sigma_bound):
        alpha = (1 - sigma) / (1 - sigma_bound)
        beta = torch.sqrt(sigma**2 - (alpha * sigma_bound) ** 2)
        return alpha, beta

    def add_noise(self, original_samples, noise, timestep):
        t_ids = self._nearest_ids(timestep, noise.device)
        sig = self.sigmas[t_ids].reshape(-1, 1, 1, 1)
        return ((1 - sig) * original_samples + sig * noise).type_as(noise)

    def add_noise_high(self, original_samples, noise, timestep, boundary_timestep):
        t_ids = self._nearest_ids(timestep, noise.device)
        b_ids = self._nearest_ids(boundary_timestep, noise.device)
        alpha, beta = self.calculate_alpha_beta_high(
            self.sigmas[t_ids].reshape(-1, 1, 1, 1),
            self.sigmas[b_ids].reshape(-1, 1, 1, 1),
        )
        return (alpha * original_samples + beta * noise).type_as(noise)

    def training_target(self, sample, noise, timestep):
        _ = timestep
        return noise - sample

    def training_weight(self, timestep):
        t = timestep.flatten(0, 1) if timestep.ndim == 2 else timestep
        self.linear_timesteps_weights = self.linear_timesteps_weights.to(t.device)
        t_ids = torch.argmin((self.timesteps.to(t.device).unsqueeze(1) - t.unsqueeze(0)).abs(), dim=0)
        return self.linear_timesteps_weights[t_ids]

    def scale_model_input(self, sample: torch.Tensor, timestep: int | None = None) -> torch.Tensor:
        _ = timestep
        return sample

    def set_shift(self, shift: float) -> None:
        self.shift = shift


EntryClass = SelfForcingFlowMatchScheduler
