# SPDX-License-Identifier: Apache-2.0
"""Configurable diffusion samplers for RL training methods."""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
from typing import Any, Literal

import torch

from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from fastvideo.pipelines import TrainingBatch
from fastvideo.train.models.base import ModelBase

SchedulerName = Literal["flow_match_euler", "model_default"]
TrajectoryName = Literal["ode", "sde_reflow"]


def _choice(raw: dict[str, Any], key: str, default: str, choices: tuple[str, ...]) -> Any:
    value = str(raw.get(key, default) or default).strip().lower()
    if value not in choices:
        raise ValueError(f"method.sampling.{key} must be one of {{{', '.join(choices)}}}, got {raw.get(key)!r}")
    return value


def _float_list(raw: dict[str, Any], key: str) -> list[float] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError(f"method.sampling.{key} must be a non-empty list when set")
    return [float(v) for v in value]


@dataclass(slots=True)
class SamplingConfig:
    """YAML-backed sampling knobs shared by RL methods."""

    num_steps: int = 25
    scheduler: SchedulerName = "model_default"
    trajectory: TrajectoryName = "ode"
    flow_shift: float | None = None
    timesteps: list[float] | None = None
    sigmas: list[float] | None = None

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> SamplingConfig:
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"method.sampling must be a mapping, got {type(raw).__name__}")
        supported_keys = sorted(field.name for field in fields(cls))
        unsupported_keys = sorted(set(raw) - set(supported_keys))
        if unsupported_keys:
            raise ValueError(f"Unsupported method.sampling key(s): {unsupported_keys}. "
                             f"Supported keys: {supported_keys}")
        scheduler = _choice(raw, "scheduler", "model_default", ("flow_match_euler", "model_default"))
        trajectory = _choice(raw, "trajectory", "ode", ("ode", "sde_reflow"))
        timesteps, sigmas = _float_list(raw, "timesteps"), _float_list(raw, "sigmas")
        if timesteps is not None and sigmas is not None and len(timesteps) != len(sigmas):
            raise ValueError("method.sampling.timesteps and method.sampling.sigmas must have the same length")
        num_steps = int(raw.get("num_steps", 25) or 25)
        if num_steps <= 0:
            raise ValueError("method.sampling.num_steps must be positive")
        shift = raw.get("flow_shift")
        flow_shift = None if shift is None or shift == "inherit" else float(shift)
        return cls(num_steps, scheduler, trajectory, flow_shift, timesteps, sigmas)


@dataclass(slots=True)
class SamplingResult:
    latents: torch.Tensor
    timesteps: torch.Tensor
    sigmas: torch.Tensor


class DiffusionSampler:
    """Thin model/scheduler sampler used by RL methods.

    This intentionally does not call FastVideo's full inference pipelines: RL training needs a sampling primitive that
    works with ``ModelBase`` wrappers without binding a method to model-family classes such as ``WanDMDPipeline``.
    """

    def __init__(self, config: SamplingConfig) -> None:
        self.config = config

    @torch.no_grad()
    def sample(self, model: ModelBase, batch: TrainingBatch, *, generator: torch.Generator | None) -> SamplingResult:
        latents = batch.latents
        if latents is None:
            raise RuntimeError("TrainingBatch.latents is required for RL sampling")
        current = torch.randn(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)
        scheduler = self._prepare_scheduler(model, current.device)
        timesteps = scheduler.timesteps.to(device=current.device)
        sigmas = scheduler.sigmas.to(device=current.device)

        original_timesteps = batch.timesteps
        pred_clean = current
        try:
            for step_idx, timestep in enumerate(timesteps):
                model_timestep = timestep.reshape(1).to(device=current.device).expand(current.shape[0]).contiguous()
                batch.timesteps = model_timestep
                if self.config.trajectory == "ode":
                    pred_noise = model.predict_noise(current,
                                                     model_timestep,
                                                     batch,
                                                     conditional=True,
                                                     attn_kind="dense")
                    current = scheduler.step(pred_noise.flatten(0, 1),
                                             timestep,
                                             current.flatten(0, 1),
                                             return_dict=False)[0].unflatten(0, pred_noise.shape[:2])
                    pred_clean = current
                    continue
                pred_clean = model.predict_x0(current, model_timestep, batch, conditional=True, attn_kind="dense")
                if step_idx < len(timesteps) - 1:
                    next_timestep = timesteps[step_idx + 1].reshape(1).to(device=current.device)
                    noise = torch.randn(pred_clean.shape,
                                        device=pred_clean.device,
                                        dtype=pred_clean.dtype,
                                        generator=generator)
                    current = model.add_noise(pred_clean, noise, next_timestep)
        finally:
            batch.timesteps = original_timesteps
        return SamplingResult(latents=pred_clean, timesteps=timesteps, sigmas=sigmas)

    def _prepare_scheduler(self, model: ModelBase, device: torch.device) -> Any:
        config = self.config
        if config.scheduler == "flow_match_euler":
            shift = getattr(model.noise_scheduler, "shift", 1.0) if config.flow_shift is None else config.flow_shift
            scheduler: Any = FlowMatchEulerDiscreteScheduler(shift=float(shift))
        else:
            scheduler = copy.deepcopy(model.noise_scheduler)
        kwargs: dict[str, Any] = {"device": device, "num_inference_steps": config.num_steps}
        for key in ("timesteps", "sigmas"):
            values = getattr(config, key)
            if values is not None:
                kwargs.update({key: values, "num_inference_steps": len(values)})
        scheduler.set_timesteps(**kwargs)
        return scheduler
