# Copyright 2025 The Kandinsky Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Diffusers scheduler for distilled Kandinsky 6 PiFlow checkpoints."""

from __future__ import annotations

import torch
from diffusers.configuration_utils import register_to_config

from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerOutput,
)


def _pad_trailing_dims(t: torch.Tensor, target_ndim: int) -> torch.Tensor:
    return t.reshape(*t.shape, *([1] * (target_ndim - t.ndim))) if t.ndim < target_ndim else t


def shift_timesteps(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Map raw flow-matching time to the shifted DiT time."""
    return shift * t / (1 + (shift - 1) * t)


class DXPolicy:
    """Network-free DX policy over one flow-matching segment."""

    def __init__(
        self,
        denoising_output: torch.Tensor,
        x_t_src: torch.Tensor,
        sigma_t_src: torch.Tensor,
        segment_size: float | torch.Tensor = 1.0,
        shift: float = 1.0,
        mode: str = "grid",
        eps: float = 1e-4,
    ) -> None:
        self.ndim = x_t_src.dim()
        self.shift = shift
        self.eps = eps
        if mode not in ("grid", "polynomial"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode

        sig_src = _pad_trailing_dims(sigma_t_src, self.ndim)
        self.raw_t_src = self._unwarp_t(sig_src)
        if isinstance(segment_size, torch.Tensor):
            segment_size = _pad_trailing_dims(segment_size, self.raw_t_src.ndim)
        self.raw_t_dst = (self.raw_t_src - segment_size).clamp(min=0)
        self.segment_size = (self.raw_t_src - self.raw_t_dst).clamp(min=eps)
        self.denoising_output_x_0 = x_t_src.unsqueeze(1) - sig_src.unsqueeze(1) * denoising_output

    @staticmethod
    def _interpolate(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        if n < 2:
            return x.squeeze(1)
        t = t.clamp(min=0, max=1) * (n - 1)
        t0 = t.floor().to(torch.long).clamp(min=0, max=n - 2)
        t1 = t0 + 1
        values = torch.gather(x, dim=1, index=torch.stack([t0, t1], dim=1).expand(-1, -1, *x.shape[2:]))
        return (t1 - t) * values[:, 0] + (t - t0) * values[:, 1]

    def _unwarp_t(self, sigma_t: torch.Tensor) -> torch.Tensor:
        return sigma_t / (self.shift + (1 - self.shift) * sigma_t)

    def pi(self, x_t: torch.Tensor, sigma_t: torch.Tensor) -> torch.Tensor:
        sig = _pad_trailing_dims(sigma_t, self.ndim)
        raw_t = self._unwarp_t(sig)
        if self.mode == "grid":
            x0 = self._interpolate(self.denoising_output_x_0, (raw_t - self.raw_t_dst) / self.segment_size)
        else:
            dt = self.raw_t_src - raw_t
            powers = torch.stack([dt**k for k in range(self.denoising_output_x_0.size(1))], dim=1)
            x0 = (powers * self.denoising_output_x_0).sum(dim=1)
        return (x_t - x0) / sig.clamp(min=self.eps)


def policy_rollout_fm(
    x_t_start: torch.Tensor,
    sigma_t_start: torch.Tensor,
    raw_t_start: torch.Tensor,
    raw_t_end: torch.Tensor,
    total_substeps: int,
    policy: DXPolicy,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate ``policy.pi`` from ``raw_t_start`` to ``raw_t_end``."""
    bcast = (x_t_start.size(0), *([1] * (x_t_start.dim() - 1)))
    raw_t = raw_t_start.reshape(bcast)
    raw_end = raw_t_end.reshape(bcast)
    sig = sigma_t_start.reshape(bcast)

    span = raw_t - raw_end
    counts = (span * total_substeps).round().to(torch.long).clamp(min=1)
    dt = span / counts
    x_cur = x_t_start
    for step_i in range(int(counts.max().item())):
        vel = policy.pi(x_cur, sig)
        raw_next = (raw_t - dt).clamp(min=0)
        sig_next = shift_timesteps(raw_next, policy.shift)
        x_next = x_cur + vel * (sig_next - sig)
        active = counts > step_i
        x_cur = torch.where(active, x_next, x_cur)
        sig = torch.where(active, sig_next, sig)
        raw_t = torch.where(active, raw_next, raw_t)
    return x_cur, sig, sig.flatten() * 1_000


class PiflowScheduler(FlowMatchEulerDiscreteScheduler):
    """Few-step scheduler for distilled Kandinsky 6 checkpoints, video/audio and super-resolution alike.

    It evaluates the model at a few grid points and integrates a network-free policy between them, so the model
    output holds ``n_grid`` predictions per sample channel. ``final_step_size_scale`` is the relative size of the last
    raw-timestep segment and ``num_policy_substeps`` the most integration substeps per raw-timestep unit.
    """

    is_piflow = True

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
        n_grid: int = 10,
        nfe: int | None = None,
        eps: float = 1e-6,
        final_step_size_scale: float = 0.5,
        num_policy_substeps: int = 128,
    ) -> None:
        if n_grid < 2:
            raise ValueError(f"PiflowScheduler requires n_grid >= 2, got {n_grid}")
        if eps <= 0:
            raise ValueError(f"PiflowScheduler requires eps > 0, got {eps}")
        if not 0 < final_step_size_scale <= 1:
            raise ValueError("PiflowScheduler requires 0 < final_step_size_scale <= 1")
        if num_policy_substeps < 1:
            raise ValueError("PiflowScheduler requires num_policy_substeps >= 1")
        super().__init__(num_train_timesteps=num_train_timesteps, shift=shift)
        self.n_grid = int(n_grid)
        self.eps = float(eps)
        self.final_step_size_scale = float(final_step_size_scale)
        self.num_policy_substeps = int(num_policy_substeps)
        self._piflow_raw_timesteps = torch.empty(0)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: list[float] | None = None,
        mu: float | None = None,
        timesteps: list[float] | None = None,
    ) -> None:
        if sigmas is not None or mu is not None or timesteps is not None:
            raise ValueError("PiflowScheduler only supports its configured distilled timestep schedule")
        if num_inference_steps is None or num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be positive, got {num_inference_steps}")
        seg = 1.0 / (num_inference_steps - (1.0 - self.final_step_size_scale))
        raw = 1.0 - torch.arange(num_inference_steps, dtype=torch.float32, device=device) * seg
        shifted = shift_timesteps(raw, float(self.config.shift))
        self.num_inference_steps = int(num_inference_steps)
        self._piflow_raw_timesteps = raw
        self.timesteps = shifted * self.config.num_train_timesteps
        self.sigmas = torch.cat((shifted, shifted.new_zeros(1)))
        self._step_index = None
        self._begin_index = None

    def _to_grid(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        if model_output.ndim != sample.ndim or model_output.shape[:-1] != sample.shape[:-1]:
            raise ValueError(
                "Piflow model output must match sample shape except for the output channels: "
                f"got {tuple(model_output.shape)} for sample {tuple(sample.shape)}"
            )
        if model_output.shape[-1] % self.n_grid != 0:
            raise ValueError(
                f"Piflow model output channels {model_output.shape[-1]} are not divisible by n_grid={self.n_grid}"
            )
        ch = model_output.shape[-1] // self.n_grid
        if ch != sample.shape[-1]:
            raise ValueError(
                "Piflow model output channels do not match the sample: "
                f"expected {sample.shape[-1] * self.n_grid}, got {model_output.shape[-1]}"
            )
        return model_output.reshape(*model_output.shape[:-1], self.n_grid, ch).movedim(-2, 1)

    def _policy_step(self, model_output: torch.Tensor, sample: torch.Tensor, step_index: int) -> torch.Tensor:
        model_output = self._to_grid(model_output, sample)
        dev, bsz, raw = sample.device, sample.shape[0], self._piflow_raw_timesteps
        raw_src = raw[step_index].to(device=dev)
        raw_dst = (raw[step_index + 1] if step_index + 1 < raw.numel() else raw.new_full((), self.eps)).to(device=dev)
        sigma = self.sigmas[step_index].to(device=dev).expand(bsz).reshape(bsz, *([1] * (sample.ndim - 1)))
        shift = float(self.config.shift)
        policy = DXPolicy(model_output, sample, sigma, (raw_src - raw_dst).expand(bsz), shift=shift, eps=self.eps)
        updated, _, _ = policy_rollout_fm(
            sample, sigma, raw_src.expand(bsz), raw_dst.expand(bsz), self.num_policy_substeps, policy
        )
        return updated.to(dtype=sample.dtype)

    def _step_index_for(self, timestep: torch.Tensor | float) -> int:
        if self.step_index is None:
            if self.begin_index is not None:
                self._step_index = self.begin_index
            else:
                t_val = torch.as_tensor(timestep, device=self.timesteps.device, dtype=self.timesteps.dtype)
                hits = torch.nonzero(self.timesteps == t_val).flatten()
                if hits.numel() == 0:
                    raise ValueError(f"timestep {t_val.item()} is not in the Piflow schedule")
                self._step_index = int(hits[1 if hits.numel() > 1 else 0].item())
        if self.step_index is None or self.step_index >= self.num_inference_steps:
            raise RuntimeError("PiflowScheduler.step called after the schedule was exhausted")
        return int(self.step_index)

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        sample: torch.FloatTensor,
        return_dict: bool = True,
    ) -> FlowMatchEulerDiscreteSchedulerOutput | tuple:
        if isinstance(timestep, (int, torch.IntTensor, torch.LongTensor)):
            raise ValueError(
                "Passing integer indices as timesteps to PiflowScheduler.step() is not supported; "
                "pass a value from scheduler.timesteps instead"
            )
        step_index = self._step_index_for(timestep)
        # PiFlow's policy rollout performs its update in float32. Keep that
        # precision across outer steps, matching the native sampler.
        updated = self._policy_step(model_output, sample.to(torch.float32), step_index)
        self._step_index += 1
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=updated) if return_dict else (updated,)


EntryClass = PiflowScheduler
