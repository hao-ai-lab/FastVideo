# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx


@dataclass(frozen=True)
class MLXDMDSchedule:
    sigmas: np.ndarray
    timesteps: np.ndarray

    @classmethod
    def from_torch_scheduler(cls, scheduler: Any) -> MLXDMDSchedule:
        sigmas = np.asarray(scheduler.sigmas.detach().to("cpu").double().numpy())
        timesteps = np.asarray(scheduler.timesteps.detach().to("cpu").double().numpy())
        return cls(sigmas=sigmas, timesteps=timesteps)

    def sigma_for(self, timestep: float) -> float:
        idx = int(np.argmin(np.abs(self.timesteps - float(timestep))))
        return float(self.sigmas[idx])


def pred_noise_to_pred_video(
    pred_noise: mx.array,
    noise_input_latent: mx.array,
    sigma: float,
) -> mx.array:
    return noise_input_latent - sigma * pred_noise


def add_noise(
    clean_latent: mx.array,
    noise: mx.array,
    sigma: float,
) -> mx.array:
    return (1.0 - sigma) * clean_latent + sigma * noise


def dmd_step(
    *,
    latents: mx.array,
    noise_input_latent: mx.array,
    pred_noise: mx.array,
    schedule: MLXDMDSchedule,
    timestep: float,
    next_timestep: float | None,
    noise: mx.array | None = None,
) -> mx.array:
    del latents
    clean = pred_noise_to_pred_video(pred_noise, noise_input_latent, schedule.sigma_for(timestep))
    if next_timestep is None:
        return clean
    if noise is None:
        raise ValueError("dmd_step requires `noise` when `next_timestep` is set (re-noise step).")
    return add_noise(clean, noise, schedule.sigma_for(next_timestep))
