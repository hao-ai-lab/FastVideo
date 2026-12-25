# SPDX-License-Identifier: Apache-2.0
# Adapted from: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/utils.py
import inspect
from typing import Any

import torch


def auto_attributes(init_func):
    """Set every __init__ argument, defaults included, on both `self` and `self.config`."""

    def wrapper(self, *args, **kwargs):
        sig = inspect.signature(init_func)
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if not hasattr(self, "config"):
            self.config = type("Config", (), {})()
        for name in list(sig.parameters)[1:]:
            if name in bound.arguments:
                value = bound.arguments[name]
                setattr(self, name, value)
                setattr(self.config, name, value)
        return init_func(self, *args, **kwargs)

    return wrapper


def set_weight_attrs(
    weight: torch.Tensor,
    weight_attrs: dict[str, Any] | None,
):
    """Set attributes on a weight tensor, refusing to overwrite existing ones."""
    if weight_attrs is None:
        return
    for key, value in weight_attrs.items():
        assert not hasattr(weight, key), (f"Overwriting existing tensor attribute: {key}")

        # NOTE(woosuk): During weight loading, we often do something like:
        # narrowed_tensor = param.data.narrow(0, offset, len)
        # narrowed_tensor.copy_(real_weight)
        # expecting narrowed_tensor and param.data to share the same storage.
        # However, on TPUs, narrowed_tensor will lazily propagate to the base
        # tensor, which is param.data, leading to the redundant memory usage.
        # This sometimes causes OOM errors during model loading. To avoid this,
        # we sync the param tensor after its weight loader is called.
        # TODO(woosuk): Remove this hack once we have a better solution.
        from fastvideo.platforms import current_platform
        if current_platform.is_tpu() and key == "weight_loader":
            value = _make_synced_weight_loader(value)
        setattr(weight, key, value)


def _make_synced_weight_loader(original_weight_loader) -> Any:

    def _synced_weight_loader(param, *args, **kwargs):
        original_weight_loader(param, *args, **kwargs)
        torch._sync(param)

    return _synced_weight_loader


def extract_layer_index(layer_name: str) -> int:
    """The one integer in a module name: "encoder.layers.1.self_attn" -> 1. "layers.0.sub.1" is an error."""
    int_vals: list[int] = []
    for subname in layer_name.split("."):
        try:
            int_vals.append(int(subname))
        except ValueError:
            continue
    assert len(int_vals) == 1, (f"layer name {layer_name} should"
                                " only contain one integer")
    return int_vals[0]


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if scale is not None:
        x = x * (1 + scale.unsqueeze(1))
    return x if shift is None else x + shift.unsqueeze(1)


_FLOAT64_SCHEDULE_ATTR = "_fastvideo_float64_schedule"


def get_float64_schedule(scheduler: Any,
                         device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return the scheduler's sigma and timestep tables as float64 on ``device``.

    The result is memoized on the scheduler and reused until it swaps the
    tables out (``set_timesteps``) or writes into them in place -- the cache
    key carries each table's version counter, so an in-place
    ``sigmas[i] = ...`` rebuilds the copy. Callers run once per denoising
    step, so converting on every call would recast and re-upload the whole
    schedule for values that do not change within a schedule.
    """
    sigmas = scheduler.sigmas
    timesteps = scheduler.timesteps
    cached = getattr(scheduler, _FLOAT64_SCHEDULE_ATTR, None)
    if cached is not None:
        cached_sigmas, cached_timesteps, versions, sigmas_f64, timesteps_f64 = cached
        if (cached_sigmas is sigmas and cached_timesteps is timesteps
                and versions == (sigmas._version, timesteps._version)
                and sigmas_f64.device == device):
            return sigmas_f64, timesteps_f64

    sigmas_f64 = sigmas.to(device=device, dtype=torch.float64)
    timesteps_f64 = timesteps.to(device=device, dtype=torch.float64)
    setattr(scheduler, _FLOAT64_SCHEDULE_ATTR,
            (sigmas, timesteps, (sigmas._version, timesteps._version), sigmas_f64, timesteps_f64))
    return sigmas_f64, timesteps_f64


def _nearest_sigma(sigmas: torch.Tensor, timesteps: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
    timestep_id = torch.argmin((timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
    return sigmas[timestep_id].reshape(-1, 1, 1, 1)


def _expand_timestep(timestep: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Bring a timestep of shape [1], [bs * num_frames] or [bs, num_frames] to [batch_size]."""
    if timestep.ndim not in (1, 2):
        raise ValueError(f"[pred_noise_to_pred_video] Invalid timestep shape: {timestep.shape}")
    if timestep.ndim == 1 and timestep.shape[0] == 1:
        return timestep.expand(batch_size)
    timestep = timestep.flatten()
    assert timestep.numel() == batch_size
    return timestep


def pred_noise_to_pred_video(pred_noise: torch.Tensor,
                             noise_input_latent: torch.Tensor,
                             timestep: torch.Tensor,
                             scheduler: Any) -> torch.Tensor:
    """Convert predicted noise to the clean latent. Both have shape [B, C, H, W], B = batch_size [* num_frames]."""
    timestep = _expand_timestep(timestep, noise_input_latent.shape[0])
    dtype, device = pred_noise.dtype, pred_noise.device
    pred_noise, noise_input_latent = pred_noise.double(), noise_input_latent.double().to(device)
    sigmas, timesteps = get_float64_schedule(scheduler, device)
    sigma_t = _nearest_sigma(sigmas, timesteps, timestep)
    return (noise_input_latent - sigma_t * pred_noise).to(dtype)


def pred_noise_to_x_bound(pred_noise: torch.Tensor, noise_input_latent: torch.Tensor, timestep: torch.Tensor,
                          boundary_timestep: torch.Tensor, scheduler: Any) -> torch.Tensor:
    """Like `pred_noise_to_pred_video`, but only denoise down to the sigma of `boundary_timestep`."""
    timestep = _expand_timestep(timestep, noise_input_latent.shape[0])
    dtype, device = pred_noise.dtype, pred_noise.device
    pred_noise, noise_input_latent = pred_noise.double(), noise_input_latent.double().to(device)
    sigmas, timesteps = get_float64_schedule(scheduler, device)
    sigma_t = _nearest_sigma(sigmas, timesteps, timestep)
    sigma_t_boundary = _nearest_sigma(sigmas, timesteps, boundary_timestep)
    return (noise_input_latent - (sigma_t - sigma_t_boundary) * pred_noise).to(dtype)
