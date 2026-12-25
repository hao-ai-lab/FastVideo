# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Literal

import torch

from fastvideo.models.schedulers.base import BaseScheduler

WeightType = Literal["uniform", "gaussian", "beta08"]


class FlowMapEulerDiscreteScheduler(BaseScheduler):
    order: int = 1

    def __init__(
        self,
        *,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.timesteps: torch.Tensor = torch.empty(0)
        self.sigmas: torch.Tensor = torch.empty(0)
        super().__init__()

    def set_shift(self, shift: float) -> None:
        self.shift = float(shift)

    def scale_model_input(
        self,
        sample: torch.Tensor,
        timestep: int | None = None,
    ) -> torch.Tensor:
        _ = timestep
        return sample

    def apply_shift(
        self,
        t: torch.Tensor,
        *,
        shift: float | None = None,
    ) -> torch.Tensor:
        s = self.shift if shift is None else float(shift)
        return t if s == 1.0 else (s * t / (1.0 + (s - 1.0) * t))

    def get_train_weight(
        self,
        t: torch.Tensor,
        *,
        weight_type: WeightType = "beta08",
    ) -> torch.Tensor:
        tf = t.float()
        if tf.numel() > 0 and tf.max() > 1.0 + 1e-6:
            tf = tf / self.num_train_timesteps
        t_norm = tf.clamp(0.0, 1.0)

        if weight_type == "uniform":
            weights = torch.ones_like(t_norm)
        elif weight_type == "gaussian":
            weights = torch.exp(-0.5 * ((t_norm - 0.5) / 0.2) ** 2)
        elif weight_type == "beta08":
            weights = t_norm * (1.0 - t_norm).clamp_min(0.0).sqrt()
        else:
            raise ValueError(f"Unknown weight_type: {weight_type!r}")

        return weights * (float(self.num_train_timesteps) / weights.sum().clamp_min(1e-8))

    def set_timesteps(
        self,
        *,
        num_inference_steps: int,
        device: torch.device | str = "cpu",
        custom_timesteps: list[float] | torch.Tensor | None = None,
    ) -> None:
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        dev = torch.device(device)
        if custom_timesteps is not None:
            ts = torch.as_tensor(custom_timesteps, dtype=torch.float32, device=dev)
            if ts.ndim != 1:
                raise ValueError(f"custom_timesteps must be 1-D, got shape {tuple(ts.shape)}")
            if not torch.all(ts[:-1] >= ts[1:]):
                raise ValueError("custom_timesteps must be descending (largest first)")
        else:
            unit = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=dev)
            ts = self.apply_shift(unit) * self.num_train_timesteps
        self.timesteps = ts
        self.sigmas = ts / self.num_train_timesteps

    def step(
        self,
        model_output: torch.Tensor,
        *,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        r_timestep: torch.Tensor,
    ) -> torch.Tensor:
        dt = (timestep.to(sample.device, dtype=sample.dtype) - r_timestep.to(sample.device, dtype=sample.dtype)) / float(
            self.num_train_timesteps
        )
        return sample - dt.view(-1, *([1] * (sample.ndim - 1))) * model_output

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        sig = (
            timestep.to(original_samples.device, dtype=original_samples.dtype) / float(self.num_train_timesteps)
        ).view(-1, *([1] * (original_samples.ndim - 1)))
        return (1.0 - sig) * original_samples + sig * noise
