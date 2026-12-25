# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 The MiniMax authors and The HuggingFace Team.

from dataclasses import dataclass

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput


@dataclass
class MiniMaxH3SchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


def _timestep_like(timestep: float | torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
    """``timestep`` on the sample's device and dtype, with trailing axes added to broadcast over it."""
    timestep = torch.as_tensor(timestep, dtype=sample.dtype, device=sample.device)
    return timestep.reshape(timestep.shape + (1, ) * (sample.ndim - timestep.ndim))


class MiniMaxH3Scheduler(SchedulerMixin, ConfigMixin):
    """Rectified-flow scheduler using MiniMax-H3's clean-time convention."""

    _compatibles: list[str] = []
    order = 1

    @register_to_config
    def __init__(
        self,
        shift: float = 12.0,
        stochastic_sampling: bool = False,
        shift_provided_sigmas: bool = False,
    ) -> None:
        """``stochastic_sampling`` switches the Euler update to Pika's re-noise step.

        It forms ``(1 - sigma_next) * x0 + sigma_next * noise`` with fresh Gaussian noise; the terminal sigma always
        returns ``x0`` without drawing noise. ``shift_provided_sigmas`` is informational: FastVideo always treats
        explicit ``set_timesteps(sigmas=...)`` values as already shifted.
        """
        self.set_shift(shift)
        self.num_inference_steps: int | None = None
        self.sigmas: torch.Tensor | None = None
        self.timesteps: torch.Tensor | None = None
        self._stochastic_sampling = bool(stochastic_sampling)
        self._shift_provided_sigmas = bool(shift_provided_sigmas)
        self._noise_generator: torch.Generator | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def shift(self) -> float:
        return self._shift

    @property
    def stochastic_sampling(self) -> bool:
        return self._stochastic_sampling

    @property
    def shift_provided_sigmas(self) -> bool:
        return self._shift_provided_sigmas

    def set_noise_generator(self, generator: torch.Generator | None) -> None:
        """Set the generator used by stochastic (re-noise) steps."""
        self._noise_generator = generator

    @property
    def step_index(self) -> int | None:
        return self._step_index

    @property
    def begin_index(self) -> int | None:
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def set_shift(self, shift: float) -> None:
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}.")
        self._shift = float(shift)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        sigmas: list[float] | torch.Tensor | None = None,
    ) -> None:
        if sigmas is None:
            if num_inference_steps is None or num_inference_steps < 2:
                raise ValueError("`set_timesteps` requires explicit `sigmas` or "
                                 f"`num_inference_steps` >= 2, got {num_inference_steps}.")
            base = torch.linspace(1.0, 0.0, int(num_inference_steps), dtype=torch.float32)
            sigma_tensor = torch.unique_consecutive(self._shift * base / (1 + (self._shift - 1) * base))
        else:
            sigma_tensor = torch.as_tensor(sigmas, dtype=torch.float32).flatten().cpu()
            if not (sigma_tensor.numel() >= 2 and bool((sigma_tensor[1:] < sigma_tensor[:-1]).all())
                    and sigma_tensor[-1].item() == 0.0):
                raise ValueError("`sigmas` must hold at least two strictly decreasing values ending at 0.0.")

        self.sigmas = sigma_tensor.to(device=device)
        self.timesteps = (1.0 - sigma_tensor[:-1]).to(device=device)
        self.num_inference_steps = int(self.timesteps.numel())
        self._step_index = None
        self._begin_index = None

    def index_for_timestep(self, timestep: float | torch.Tensor) -> int:
        if self.timesteps is None:
            raise ValueError("Call `set_timesteps` before looking up a timestep.")
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.to(self.timesteps.device)
        indices = (self.timesteps == timestep).nonzero()
        if len(indices) == 0:
            raise ValueError("Passed `timestep` is not in `self.timesteps`.")
        return indices[0].item()

    def scale_model_input(self, sample: torch.Tensor, timestep: float | torch.Tensor | None = None) -> torch.Tensor:
        return sample

    def scale_noise(
        self,
        sample: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        noise: torch.FloatTensor,
    ) -> torch.FloatTensor:
        timestep = _timestep_like(timestep, sample)
        return timestep * sample + (1.0 - timestep) * noise

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        sample: torch.FloatTensor,
        return_dict: bool = True,
    ) -> MiniMaxH3SchedulerOutput | tuple[torch.FloatTensor]:
        if isinstance(timestep, int) or (isinstance(timestep, torch.Tensor) and not timestep.is_floating_point()):
            raise ValueError("Pass a floating-point value from `scheduler.timesteps`, not an integer index.")
        if self.sigmas is None or self.timesteps is None:
            raise ValueError("Call `set_timesteps` before `step`.")
        if self._step_index is None:
            self._step_index = self.index_for_timestep(timestep) if self._begin_index is None else self._begin_index

        # H3 deliberately derives x0's sigma from the transformer timestep, while
        # the Euler ratio below uses the stored grid. Keep the two float32 paths separate.
        denoised = sample + (1 - _timestep_like(timestep, sample)) * model_output

        compute_dtype = torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
        sigma_next = self.sigmas[self._step_index + 1].to(device=sample.device, dtype=compute_dtype)
        if self._stochastic_sampling:
            if self._noise_generator is None:
                raise ValueError("Stochastic MiniMax-H3 sampling needs a noise generator; call "
                                 "`set_noise_generator` before `step`.")
            if float(sigma_next) == 0.0:
                prev_sample = denoised
            else:
                noise = torch.randn(sample.shape,
                                    generator=self._noise_generator,
                                    device=sample.device,
                                    dtype=torch.float32)
                prev_sample = (1.0 - sigma_next) * denoised.to(compute_dtype) + sigma_next * noise
        else:
            ratio = sigma_next / self.sigmas[self._step_index].to(device=sample.device, dtype=compute_dtype)
            prev_sample = ratio * sample.to(compute_dtype) + (1.0 - ratio) * denoised.to(compute_dtype)
        prev_sample = prev_sample.to(sample.dtype)
        self._step_index += 1
        return MiniMaxH3SchedulerOutput(prev_sample=prev_sample) if return_dict else (prev_sample, )


EntryClass = MiniMaxH3Scheduler
