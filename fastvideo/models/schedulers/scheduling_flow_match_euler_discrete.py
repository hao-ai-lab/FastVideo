# SPDX-License-Identifier: Apache-2.0

# Copyright 2024 Stability AI, Katherine Crowson and The HuggingFace Team. All rights reserved.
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
# ==============================================================================
#
# Modified from diffusers==0.29.2
#
# ==============================================================================
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.stats
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput

from fastvideo.logger import init_logger
from fastvideo.models.schedulers.base import BaseScheduler

logger = init_logger(__name__)


@dataclass
class FlowMatchEulerDiscreteSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


class FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin, BaseScheduler):
    _compatibles: list[Any] = []
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_dynamic_shifting: bool = False,
        base_shift: float | None = 0.5,
        max_shift: float | None = 1.15,
        base_image_seq_len: int | None = 256,
        max_image_seq_len: int | None = 4096,
        invert_sigmas: bool = False,
        shift_terminal: float | None = None,
        use_karras_sigmas: bool | None = False,
        use_exponential_sigmas: bool | None = False,
        use_beta_sigmas: bool | None = False,
        time_shift_type: str = "exponential",
        stochastic_sampling: bool = False,
        final_sigmas_type: str = "sigma_min",
        sigma_max: float | None = None,
        sigma_min: float | None = None,
        sigma_data: float | None = None,
        use_reference_discrete_timesteps: bool = False,
    ):
        if sum([self.config.use_beta_sigmas, self.config.use_exponential_sigmas, self.config.use_karras_sigmas]) > 1:
            raise ValueError(
                "Only one of `config.use_beta_sigmas`, `config.use_exponential_sigmas`, `config.use_karras_sigmas` can be used."
            )
        if time_shift_type not in {"exponential", "linear"}:
            raise ValueError("`time_shift_type` must either be 'exponential' or 'linear'.")

        raw_ts = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        sigmas = torch.from_numpy(raw_ts).to(dtype=torch.float32) / num_train_timesteps
        if not use_dynamic_shifting:  # otherwise set_timesteps shifts by the image resolution
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.timesteps = sigmas * num_train_timesteps
        self.num_train_timesteps = num_train_timesteps
        self._step_index: int | None = None
        self._begin_index: int | None = None
        self._shift = shift
        self.sigmas = sigmas.to("cpu")  # to avoid too much CPU/GPU communication
        self.sigma_min = sigma_min if sigma_min is not None else self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()
        BaseScheduler.__init__(self)

    @property
    def shift(self) -> float:
        return self._shift

    @property
    def step_index(self) -> int | None:
        return self._step_index

    @property
    def begin_index(self) -> int | None:
        return self._begin_index

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.set_begin_index
    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def set_shift(self, shift: float) -> None:
        self._shift = shift

    def scale_noise(
        self,
        sample: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        noise: torch.FloatTensor | None = None,
    ) -> torch.FloatTensor:
        sigmas = self.sigmas.to(device=sample.device, dtype=sample.dtype)
        if sample.device.type == "mps" and torch.is_floating_point(timestep):  # type: ignore[arg-type]
            # mps does not support float64
            sched_ts = self.timesteps.to(sample.device, dtype=torch.float32)
            ts = timestep.to(sample.device, dtype=torch.float32)  # type: ignore[union-attr]
        else:
            sched_ts = self.timesteps.to(sample.device)
            assert isinstance(timestep, torch.Tensor)
            ts = timestep.to(sample.device)

        # begin_index is None in training, or when the pipeline does not call set_begin_index
        if self.begin_index is None:
            indices = [self.index_for_timestep(t, sched_ts) for t in ts]
        elif self.step_index is not None:  # after the first denoising step (inpainting)
            indices = [self.step_index] * ts.shape[0]
        else:  # before the first denoising step (img2img)
            indices = [self.begin_index] * ts.shape[0]

        sig = sigmas[indices].flatten()
        sig = sig.reshape(-1, *([1] * (sample.ndim - 1)))
        return sig * noise + (1.0 - sig) * sample  # type: ignore[operator,return-value]

    def _sigma_to_t(self, sigma: float) -> float:
        return sigma * self.config.num_train_timesteps

    def time_shift(self, mu: float, sigma: float, t: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if self.config.time_shift_type == "exponential":
            return self._time_shift_exponential(mu, sigma, t)
        if self.config.time_shift_type == "linear":
            return self._time_shift_linear(mu, sigma, t)
        raise ValueError(f"Unknown time_shift_type: {self.config.time_shift_type}")

    def _time_shift_exponential(self, mu: float, sigma: float,
                                t: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        scale = np.exp(mu) if isinstance(t, np.ndarray) else math.exp(mu)
        return scale / (scale + (1 / t - 1)**sigma)

    def _time_shift_linear(self, mu: float, sigma: float, t: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        return mu / (mu + (1 / t - 1)**sigma)

    # https://github.com/Lightricks/LTX-Video/blob/a01a171f8fe3d99dce2728d60a73fecf4d4238ae/ltx_video/schedulers/rf.py#L51
    def stretch_shift_to_terminal(self, t: torch.Tensor) -> torch.Tensor:
        one_minus = 1 - t
        return 1 - one_minus / (one_minus[-1] / (1 - self.config.shift_terminal))

    def _sigma_bounds(self, in_sigmas: torch.Tensor) -> tuple[float, float]:
        s_min = getattr(self.config, "sigma_min", None)
        s_max = getattr(self.config, "sigma_max", None)
        return (
            s_min if s_min is not None else in_sigmas[-1].item(),
            s_max if s_max is not None else in_sigmas[0].item(),
        )

    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._convert_to_karras
    def _convert_to_karras(self, in_sigmas: torch.Tensor, num_inference_steps: int) -> torch.Tensor:
        s_min, s_max = self._sigma_bounds(in_sigmas)
        rho = 7.0  # 7.0 is the value used in the paper
        ramp = np.linspace(0, 1, num_inference_steps)
        lo, hi = s_min ** (1 / rho), s_max ** (1 / rho)
        out = (hi + ramp * (lo - hi)) ** rho
        return torch.from_numpy(out).to(dtype=in_sigmas.dtype, device=in_sigmas.device)

    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._convert_to_exponential
    def _convert_to_exponential(self, in_sigmas: torch.Tensor, num_inference_steps: int) -> torch.Tensor:
        s_min, s_max = self._sigma_bounds(in_sigmas)
        out = np.exp(np.linspace(math.log(s_max), math.log(s_min), num_inference_steps))
        return torch.from_numpy(out).to(dtype=in_sigmas.dtype, device=in_sigmas.device)

    # "Beta Sampling is All You Need" [arXiv:2407.12173] (Lee et. al, 2024)
    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._convert_to_beta
    def _convert_to_beta(
        self,
        in_sigmas: torch.Tensor,
        num_inference_steps: int,
        alpha: float = 0.6,
        beta: float = 0.6,
    ) -> torch.Tensor:
        s_min, s_max = self._sigma_bounds(in_sigmas)
        grid = 1 - np.linspace(0, 1, num_inference_steps)
        out = np.array([s_min + scipy.stats.beta.ppf(u, alpha, beta) * (s_max - s_min) for u in grid])
        return torch.from_numpy(out).to(dtype=in_sigmas.dtype, device=in_sigmas.device)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device = None,
        sigmas: list[float] | None = None,
        mu: float | None = None,
        timesteps: list[float] | None = None,
    ) -> None:
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError("`mu` must be passed when `use_dynamic_shifting` is set to be `True`")
        if sigmas is not None and timesteps is not None and len(sigmas) != len(timesteps):
            raise ValueError("`sigmas` and `timesteps` should have the same length")

        if num_inference_steps is not None:
            if (sigmas is not None and len(sigmas) != num_inference_steps) or (
                timesteps is not None and len(timesteps) != num_inference_steps
            ):
                raise ValueError(
                    "`sigmas` and `timesteps` should have the same length as num_inference_steps, if `num_inference_steps` is provided"
                )
        elif sigmas is not None:
            num_inference_steps = len(sigmas)
        elif timesteps is not None:
            num_inference_steps = len(timesteps)
        else:
            raise ValueError("Either num_inference_steps, sigmas, or timesteps must be provided")

        self.num_inference_steps = num_inference_steps
        has_custom_ts = timesteps is not None
        ts_arr = np.array(timesteps).astype(np.float32) if has_custom_ts else None

        if sigmas is None:
            if ts_arr is None:
                t_hi, t_lo = self._sigma_to_t(self.sigma_max), self._sigma_to_t(self.sigma_min)
                # Keep numpy's float64 default: float32 silently shifts the rounded timesteps of every existing model.
                # Reference schedulers such as MMAudio build num_steps+1 points and drop the terminal one.
                ts_arr = (
                    np.linspace(t_hi, t_lo, num_inference_steps + 1)[:-1]
                    if self.config.use_reference_discrete_timesteps
                    else np.linspace(t_hi, t_lo, num_inference_steps)
                )
            sig_arr = ts_arr / self.config.num_train_timesteps
        else:
            sig_arr = np.array(sigmas).astype(np.float32)
            num_inference_steps = len(sig_arr)

        if self.config.use_dynamic_shifting:
            assert mu is not None, "mu cannot be None when use_dynamic_shifting is True"
            sig_arr = self.time_shift(mu, 1.0, sig_arr)  # type: ignore[assignment]
        else:
            sig_arr = self.shift * sig_arr / (1 + (self.shift - 1) * sig_arr)

        if self.config.shift_terminal:
            sig_arr = self.stretch_shift_to_terminal(torch.from_numpy(sig_arr).to(torch.float32)).numpy()

        for flag, fn in (
            (self.config.use_karras_sigmas, self._convert_to_karras),
            (self.config.use_exponential_sigmas, self._convert_to_exponential),
            (self.config.use_beta_sigmas, self._convert_to_beta),
        ):
            if flag:
                sig_arr = fn(torch.from_numpy(sig_arr).to(torch.float32), num_inference_steps).numpy()
                break

        sig_t = torch.from_numpy(sig_arr).to(dtype=torch.float32, device=device)
        ts_t = (
            torch.from_numpy(ts_arr).to(dtype=torch.float32, device=device)
            if has_custom_ts and ts_arr is not None
            else sig_t * self.config.num_train_timesteps
        )

        if self.config.invert_sigmas:  # only required in Mochi
            sig_t = 1.0 - sig_t
            ts_t = sig_t * self.config.num_train_timesteps
            sig_t = torch.cat((sig_t, torch.ones(1, device=sig_t.device)))
        else:
            sig_t = torch.cat((sig_t, torch.zeros(1, device=sig_t.device)))

        self.timesteps = ts_t
        self.sigmas = sig_t
        self._step_index = None
        self._begin_index = None

    def index_for_timestep(
        self,
        timestep: float | torch.FloatTensor,
        schedule_timesteps: torch.Tensor | None = None,
    ) -> int:
        sched = self.timesteps if schedule_timesteps is None else schedule_timesteps
        # The very first `step` takes the second match (or the only one), so that starting in the middle of the
        # denoising schedule (e.g. image-to-image) does not skip a sigma.
        hits = (sched == timestep).nonzero()
        return hits[1 if len(hits) > 1 else 0].item()

    def _init_step_index(self, timestep: float | torch.FloatTensor) -> None:
        if self.begin_index is not None:
            self._step_index = self._begin_index
            return
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else timestep
        self._step_index = self.index_for_timestep(t)

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: int | torch.Tensor,
        sample: torch.FloatTensor,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        generator: torch.Generator | None = None,
        per_token_timesteps: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> FlowMatchEulerDiscreteSchedulerOutput | tuple[torch.FloatTensor, ...]:
        if isinstance(timestep, int | torch.IntTensor | torch.LongTensor):
            raise ValueError(
                "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                " `FlowMatchEulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                " one of the `scheduler.timesteps` as a timestep."
            )
        if self.step_index is None:
            self._init_step_index(timestep)  # type: ignore[arg-type]

        # Upcast to avoid precision issues when computing prev_sample
        sample_f32 = sample.to(torch.float32)
        if per_token_timesteps is not None:
            tok_sig = per_token_timesteps / self.config.num_train_timesteps
            sched = self.sigmas[:, None, None]
            lower = ((sched < tok_sig[None] - 1e-6) * sched).max(dim=0).values
            cur_sig = tok_sig[..., None]
            nxt_sig = lower[..., None]
            dt = cur_sig - nxt_sig
        else:
            cur_sig = self.sigmas[self._step_index]
            nxt_sig = self.sigmas[self._step_index + 1]
            dt = nxt_sig - cur_sig

        if self.config.stochastic_sampling:
            x0 = sample_f32 - cur_sig * model_output
            prev = (1.0 - nxt_sig) * x0 + nxt_sig * torch.randn_like(sample_f32)
        else:
            prev = sample_f32 + dt * model_output

        self._step_index += 1
        if per_token_timesteps is None:  # back to the model dtype
            prev = prev.to(model_output.dtype)

        if not return_dict:
            return (prev,)  # type: ignore[return-value]
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev)  # type: ignore[arg-type]

    def add_noise(
        self,
        clean_latent: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.IntTensor,
    ) -> torch.Tensor:
        # timestep has shape [1], [bs * num_frames] or [bs, num_frames]
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
            assert timestep.numel() == clean_latent.shape[0]
        elif timestep.ndim == 1:
            if timestep.shape[0] == 1:
                timestep = timestep.expand(clean_latent.shape[0])
            else:
                assert timestep.numel() == clean_latent.shape[0]
        else:
            raise ValueError(f"[add_noise] Invalid timestep shape: {timestep.shape}")

        self.sigmas = self.sigmas.to(noise.device)
        self.timesteps = self.timesteps.to(noise.device)
        t_ids = torch.argmin((self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sig = self.sigmas[t_ids].reshape(-1, 1, 1, 1)
        return ((1 - sig) * clean_latent + sig * noise).type_as(noise)

    def scale_model_input(self, sample: torch.Tensor, timestep: int | None = None) -> torch.Tensor:
        return sample

    def __len__(self) -> int:
        return self.config.num_train_timesteps


EntryClass = FlowMatchEulerDiscreteScheduler
