# SPDX-License-Identifier: Apache-2.0
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput
import torch

from fastvideo.logger import init_logger
from fastvideo.models.schedulers.base import BaseScheduler

logger = init_logger(__name__)


class SelfForcingFlowMatchSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


class SelfForcingFlowMatchScheduler(BaseScheduler, ConfigMixin, SchedulerMixin):
    config_name = "scheduler_config.json"
    order = 1

    @register_to_config
    def __init__(self,
                 num_inference_steps=100,
                 num_train_timesteps=1000,
                 shift=3.0,
                 sigma_max=1.0,
                 sigma_min=0.003 / 1.002,
                 inverse_timesteps=False,
                 extra_one_step=False,
                 reverse_sigmas=False,
                 training=False):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.set_timesteps(num_inference_steps, training=training)

    def set_timesteps(self,
                      num_inference_steps=100,
                      denoising_strength=1.0,
                      training=False,
                      return_dict=False,
                      **kwargs):
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1)[:-1]
        else:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps)
        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])
        self.sigmas = self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:
            y = torch.exp(-2 * ((self.timesteps - num_inference_steps / 2) / num_inference_steps)**2)
            y_shifted = y - y.min()
            self.linear_timesteps_weights = y_shifted * (num_inference_steps / y_shifted.sum())

    def _schedule_to(self, device):
        self.sigmas = self.sigmas.to(device)
        self.timesteps = self.timesteps.to(device)

    def _nearest_ids(self, timestep):
        return torch.argmin((self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)

    def step(self,
             model_output: torch.FloatTensor,
             timestep: torch.FloatTensor,
             sample: torch.FloatTensor,
             to_final=False,
             return_dict=False,
             **kwargs):
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        elif timestep.ndim == 0:
            # handles the case where timestep is a scalar, this occurs when we
            # use this scheduler for ODE trajectory
            timestep = timestep.unsqueeze(0)

        self._schedule_to(model_output.device)
        timestep_id = self._nearest_ids(timestep.to(model_output.device))
        sigma = self.sigmas[timestep_id].reshape(-1, 1, 1, 1)
        if to_final or (timestep_id + 1 >= len(self.timesteps)).any():
            sigma_ = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            sigma_ = self.sigmas[timestep_id + 1].reshape(-1, 1, 1, 1)
        prev_sample = sample + model_output * (sigma_ - sigma)
        if isinstance(prev_sample, torch.Tensor | float) and not return_dict:
            return (prev_sample, )
        return SelfForcingFlowMatchSchedulerOutput(prev_sample=prev_sample)

    @staticmethod
    def calculate_alpha_beta_high(sigma, sigma_bound):
        alpha = (1 - sigma) / (1 - sigma_bound)
        beta = torch.sqrt(sigma**2 - (alpha * sigma_bound)**2)
        return alpha, beta

    def add_noise(self, original_samples, noise, timestep):
        """Noise [B*T, C, H, W] latents at timesteps of shape [B*T] or [B, T]; ``timestep`` must be on noise.device."""
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self._schedule_to(noise.device)
        sigma = self.sigmas[self._nearest_ids(timestep)].reshape(-1, 1, 1, 1)
        return ((1 - sigma) * original_samples + sigma * noise).type_as(noise)

    def add_noise_high(self, original_samples, noise, timestep, boundary_timestep):
        """Like ``add_noise``, for latents already noised to ``boundary_timestep``."""
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        if boundary_timestep.ndim == 2:
            boundary_timestep = boundary_timestep.flatten(0, 1)
        self._schedule_to(noise.device)
        sigma = self.sigmas[self._nearest_ids(timestep)].reshape(-1, 1, 1, 1)
        sigma_boundary = self.sigmas[self._nearest_ids(boundary_timestep)].reshape(-1, 1, 1, 1)
        alpha, beta = self.calculate_alpha_beta_high(sigma, sigma_boundary)
        return (alpha * original_samples + beta * noise).type_as(noise)

    def training_target(self, sample, noise, timestep):
        return noise - sample

    def training_weight(self, timestep):
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.linear_timesteps_weights = self.linear_timesteps_weights.to(timestep.device)
        timestep_id = torch.argmin((self.timesteps.unsqueeze(1) - timestep.unsqueeze(0)).abs(), dim=0)
        return self.linear_timesteps_weights[timestep_id]

    def scale_model_input(self, sample: torch.Tensor, timestep: int | None = None) -> torch.Tensor:
        return sample

    def set_shift(self, shift: float) -> None:
        self.shift = shift


EntryClass = SelfForcingFlowMatchScheduler
