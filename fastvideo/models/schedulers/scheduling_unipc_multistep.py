# Copyright 2025 TSAIL Team and The HuggingFace Team. All rights reserved.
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

# DISCLAIMER: check https://huggingface.co/papers/2302.04867 and https://github.com/wl-zhao/UniPC for more info
# The codebase is modified based on https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_dpmsolver_multistep.py
# ==============================================================================
#
# Modified from diffusers==0.35.0.dev0
#
# ==============================================================================

import math
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import KarrasDiffusionSchedulers, SchedulerMixin, SchedulerOutput
from diffusers.utils import deprecate, is_scipy_available

from fastvideo.models.schedulers.base import BaseScheduler

if is_scipy_available():
    import scipy.stats


# Copied from diffusers.schedulers.scheduling_ddpm.betas_for_alpha_bar
def betas_for_alpha_bar(num_diffusion_timesteps, max_beta=0.999, alpha_transform_type="cosine"):
    if alpha_transform_type == "cosine":
        bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    elif alpha_transform_type == "exp":
        bar = lambda t: math.exp(t * -12.0)
    else:
        raise ValueError(f"Unsupported alpha_transform_type: {alpha_transform_type}")
    n = num_diffusion_timesteps
    return torch.tensor([min(1.0 - bar((i + 1) / n) / bar(i / n), max_beta) for i in range(n)], dtype=torch.float32)


# Algorithm 1 of https://huggingface.co/papers/2305.08891
# Copied from diffusers.schedulers.scheduling_ddim.rescale_zero_terminal_snr
# Rescales betas to have zero terminal SNR Based on https://huggingface.co/papers/2305.08891 (Algorithm 1)
def rescale_zero_terminal_snr(betas):
    s = torch.cumprod(1.0 - betas, dim=0).sqrt()
    s0, s_end = s[0].clone(), s[-1].clone()
    ab = ((s - s_end) * (s0 / (s0 - s_end))) ** 2
    return 1.0 - torch.cat((ab[:1], ab[1:] / ab[:-1]))


def _build_betas(n_steps, b_start, b_end, schedule, trained, cls):
    if trained is not None:
        return torch.tensor(trained, dtype=torch.float32)
    if schedule == "linear":
        return torch.linspace(b_start, b_end, n_steps, dtype=torch.float32)
    if schedule == "scaled_linear":
        return torch.linspace(b_start**0.5, b_end**0.5, n_steps, dtype=torch.float32) ** 2
    if schedule == "squaredcos_cap_v2":
        return betas_for_alpha_bar(n_steps)
    raise NotImplementedError(f"{schedule} is not implemented for {cls}")


def _resolve_legacy_call(args, kwargs, legacy_key, legacy_label, required):
    legacy = args[0] if args else kwargs.pop(legacy_key, None)
    resolved = []
    for idx, (name, val) in enumerate(required, start=1):
        if val is None:
            if len(args) > idx:
                val = args[idx]
            else:
                raise ValueError(f"missing `{name}` as a required keyword argument")
        resolved.append(val)
    if legacy is not None:
        deprecate(
            legacy_label,
            "1.0.0",
            f"Passing `{legacy_label}` is deprecated and has no effect as model output conversion is now handled via an internal counter `self.step_index`",
        )
    return resolved


class UniPCMultistepScheduler(SchedulerMixin, ConfigMixin, BaseScheduler):
    _compatibles = [e.name for e in KarrasDiffusionSchedulers]
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        trained_betas: Optional[Union[np.ndarray, List[float]]] = None,
        solver_order: int = 2,
        prediction_type: str = "epsilon",
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: List[int] = [],
        solver_p: SchedulerMixin = None,
        use_karras_sigmas: Optional[bool] = False,
        use_exponential_sigmas: Optional[bool] = False,
        use_beta_sigmas: Optional[bool] = False,
        use_flow_sigmas: Optional[bool] = False,
        flow_shift: Optional[float] = 1.0,
        timestep_spacing: str = "linspace",
        steps_offset: int = 0,
        final_sigmas_type: Optional[str] = "zero",
        rescale_betas_zero_snr: bool = False,
        use_dynamic_shifting: bool = False,
        time_shift_type: str = "exponential",
    ):
        cfg = self.config
        if cfg.use_beta_sigmas and not is_scipy_available():
            raise ImportError("Make sure to install scipy if you want to use beta sigmas.")
        if sum((cfg.use_beta_sigmas, cfg.use_exponential_sigmas, cfg.use_karras_sigmas)) > 1:
            raise ValueError(
                "Only one of `config.use_beta_sigmas`, `config.use_exponential_sigmas`, `config.use_karras_sigmas` can be used."
            )

        betas = _build_betas(num_train_timesteps, beta_start, beta_end, beta_schedule, trained_betas, self.__class__)
        self.betas = rescale_zero_terminal_snr(betas) if rescale_betas_zero_snr else betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        if rescale_betas_zero_snr:
            # Close to 0 without being 0 so first sigma is not inf
            # FP16 smallest positive subnormal works well here
            self.alphas_cumprod[-1] = 2**-24

        # Currently we only support VP-type noise schedule
        self.alpha_t = torch.sqrt(self.alphas_cumprod)
        self.sigma_t = torch.sqrt(1 - self.alphas_cumprod)
        self.lambda_t = torch.log(self.alpha_t) - torch.log(self.sigma_t)
        self.sigmas = (((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5).to("cpu")  # avoid CPU/GPU communication
        self.init_noise_sigma = 1.0

        if solver_type not in ("bh1", "bh2"):
            if solver_type in ("midpoint", "heun", "logrho"):
                self.register_to_config(solver_type="bh2")
            else:
                raise NotImplementedError(f"{solver_type} is not implemented for {self.__class__}")

        self.predict_x0 = predict_x0
        self.num_inference_steps = None
        self.timesteps = torch.from_numpy(
            np.linspace(0, num_train_timesteps - 1, num_train_timesteps, dtype=np.float32)[::-1].copy()
        )
        self.num_train_timesteps = num_train_timesteps
        self.model_outputs = [None] * solver_order
        self.timestep_list = [None] * solver_order
        self.lower_order_nums = 0
        self.disable_corrector = disable_corrector
        self.solver_p = solver_p
        self.last_sample = None
        self._step_index = None
        self._begin_index = None
        BaseScheduler.__init__(self)

    @property
    def step_index(self):
        return self._step_index

    @property
    def begin_index(self):
        return self._begin_index

    def set_shift(self, shift: float) -> None:
        self.config.flow_shift = shift

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.set_begin_index
    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def _base_timesteps(self, num_inference_steps: int) -> np.ndarray:
        cfg = self.config
        n = cfg.num_train_timesteps
        # The spacings follow Table 2 of https://huggingface.co/papers/2305.08891
        if cfg.timestep_spacing == "linspace":
            return np.linspace(0, n - 1, num_inference_steps + 1).round()[::-1][:-1].copy().astype(np.int64)
        # Cast to int to avoid issues when num_inference_steps is a power of 3.
        if cfg.timestep_spacing == "leading":
            ts = (np.arange(0, num_inference_steps + 1) * (n // (num_inference_steps + 1))).round()[::-1][:-1].copy()
            ts = ts.astype(np.int64)
            ts += cfg.steps_offset
            return ts
        if cfg.timestep_spacing == "trailing":
            return np.arange(n, 0, -(n / num_inference_steps)).round().copy().astype(np.int64) - 1
        raise ValueError(
            f"{cfg.timestep_spacing} is not supported. Please make sure to choose one of 'linspace', 'leading' or 'trailing'."
        )

    def _append_final_sigma(self, sigmas: np.ndarray, sigma_min=None) -> np.ndarray:
        kind = self.config.final_sigmas_type
        if kind == "sigma_min":
            tail = sigmas[-1] if sigma_min is None else sigma_min
        elif kind == "zero":
            tail = 0
        else:
            raise ValueError(f"`final_sigmas_type` must be one of 'zero', or 'sigma_min', but got {kind}")
        return np.concatenate([sigmas, [tail]]).astype(np.float32)

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Union[str, torch.device] = None,
        mu: Optional[float] = None,
    ):
        cfg = self.config
        if mu is not None:
            assert cfg.use_dynamic_shifting and cfg.time_shift_type == "exponential"
            cfg.flow_shift = np.exp(mu)

        timesteps = self._base_timesteps(num_inference_steps)
        base_sigmas = np.array(((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5)

        if cfg.use_karras_sigmas or cfg.use_exponential_sigmas or cfg.use_beta_sigmas:
            log_sigmas = np.log(base_sigmas)
            flipped = np.flip(base_sigmas).copy()
            if cfg.use_karras_sigmas:
                conv = self._convert_to_karras
            else:
                conv = self._convert_to_exponential if cfg.use_exponential_sigmas else self._convert_to_beta
            sigmas = conv(in_sigmas=flipped, num_inference_steps=num_inference_steps)
            timesteps = np.array([self._sigma_to_t(s, log_sigmas) for s in sigmas])
            if cfg.use_karras_sigmas:
                timesteps = timesteps.round()
            sigmas = self._append_final_sigma(sigmas)
        elif cfg.use_flow_sigmas:
            raw = 1.0 - np.linspace(1, 1 / cfg.num_train_timesteps, num_inference_steps + 1)
            shift = cfg.flow_shift
            sigmas = np.flip(shift * raw / (1 + (shift - 1) * raw))[:-1].copy()
            timesteps = (sigmas * cfg.num_train_timesteps).copy()
            sigmas = self._append_final_sigma(sigmas)
        else:
            sigmas = np.interp(timesteps, np.arange(0, len(base_sigmas)), base_sigmas)
            sigmas = self._append_final_sigma(sigmas, ((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]) ** 0.5)

        self.sigmas = torch.from_numpy(sigmas).to("cpu")
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(timesteps)
        self.model_outputs = [None] * cfg.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        if self.solver_p:
            self.solver_p.set_timesteps(self.num_inference_steps, device=device)
        self._step_index = None
        self._begin_index = None

    # "Dynamic thresholding" from https://huggingface.co/papers/2205.11487
    # Copied from diffusers.schedulers.scheduling_ddpm.DDPMScheduler._threshold_sample
    def _threshold_sample(self, sample: torch.Tensor) -> torch.Tensor:
        orig_dtype = sample.dtype
        bsz, channels, *rest = sample.shape
        # Upcast for the quantile; clamp is not implemented for cpu half either.
        work = sample if orig_dtype in (torch.float32, torch.float64) else sample.float()
        flat = work.reshape(bsz, channels * np.prod(rest))
        s = torch.quantile(flat.abs(), self.config.dynamic_thresholding_ratio, dim=1)
        s = torch.clamp(s, min=1, max=self.config.sample_max_value).unsqueeze(1)
        return (torch.clamp(flat, -s, s) / s).reshape(bsz, channels, *rest).to(orig_dtype)

    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._sigma_to_t
    def _sigma_to_t(self, sigma, log_sigmas):
        log_sigma = np.log(np.maximum(sigma, 1e-10))
        dists = log_sigma - log_sigmas[:, np.newaxis]
        low_idx = np.cumsum((dists >= 0), axis=0).argmax(axis=0).clip(max=log_sigmas.shape[0] - 2)
        high_idx = low_idx + 1
        low, high = log_sigmas[low_idx], log_sigmas[high_idx]
        w = np.clip((low - log_sigma) / (low - high), 0, 1)
        return ((1 - w) * low_idx + w * high_idx).reshape(sigma.shape)

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler._sigma_to_alpha_sigma_t
    def _sigma_to_alpha_sigma_t(self, sigma):
        if self.config.use_flow_sigmas:
            return 1 - sigma, sigma
        alpha_t = 1 / ((sigma**2 + 1) ** 0.5)
        return alpha_t, sigma * alpha_t

    def _sigma_bounds(self, in_sigmas) -> tuple[float, float]:
        s_min = getattr(self.config, "sigma_min", None)
        s_max = getattr(self.config, "sigma_max", None)
        return (in_sigmas[-1].item() if s_min is None else s_min, in_sigmas[0].item() if s_max is None else s_max)

    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._convert_to_karras
    def _convert_to_karras(self, in_sigmas: torch.Tensor, num_inference_steps) -> torch.Tensor:
        s_min, s_max = self._sigma_bounds(in_sigmas)
        rho = 7.0  # 7.0 is the value used in the paper
        inv_min, inv_max = s_min ** (1 / rho), s_max ** (1 / rho)
        return (inv_max + np.linspace(0, 1, num_inference_steps) * (inv_min - inv_max)) ** rho

    # Copied from diffusers.schedulers.scheduling_euler_discrete.EulerDiscreteScheduler._convert_to_exponential
    def _convert_to_exponential(self, in_sigmas: torch.Tensor, num_inference_steps: int) -> torch.Tensor:
        s_min, s_max = self._sigma_bounds(in_sigmas)
        return np.exp(np.linspace(math.log(s_max), math.log(s_min), num_inference_steps))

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
        return np.array([
            s_min + scipy.stats.beta.ppf(ts, alpha, beta) * (s_max - s_min)
            for ts in 1 - np.linspace(0, 1, num_inference_steps)
        ])

    def convert_model_output(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        (sample,) = _resolve_legacy_call(args, kwargs, "timestep", "timesteps", [("sample", sample)])
        sigma = self.sigmas[self.step_index]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma)
        pred_type = self.config.prediction_type

        if self.predict_x0:
            if pred_type == "epsilon":
                x0 = (sample - sigma_t * model_output) / alpha_t
            elif pred_type == "sample":
                x0 = model_output
            elif pred_type == "v_prediction":
                x0 = alpha_t * sample - sigma_t * model_output
            elif pred_type == "flow_prediction":
                x0 = sample - sigma * model_output
            else:
                raise ValueError(
                    f"prediction_type given as {pred_type} must be one of `epsilon`, `sample`, "
                    "`v_prediction`, or `flow_prediction` for the UniPCMultistepScheduler."
                )
            return self._threshold_sample(x0) if self.config.thresholding else x0

        if pred_type == "epsilon":
            return model_output
        if pred_type == "sample":
            return (sample - alpha_t * model_output) / sigma_t
        if pred_type == "v_prediction":
            return alpha_t * model_output + sigma_t * sample
        raise ValueError(
            f"prediction_type given as {pred_type} must be one of `epsilon`, `sample`, or"
            " `v_prediction` for the UniPCMultistepScheduler."
        )

    def _bh_update_terms(self, x: torch.Tensor, t_idx: int, s0_idx: int, order: int, device, corrector: bool):
        """The parts UniP and UniC share. Keep the order of the tensor operations: autograd sums gradients by it."""
        m0 = self.model_outputs[-1]
        sigma_t, sigma_s0 = self.sigmas[t_idx], self.sigmas[s0_idx]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)
        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks, d1s = [], []
        for i in range(1, order):
            mi = self.model_outputs[-(i + 1)]
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[s0_idx - i])
            rk = (torch.log(alpha_si) - torch.log(sigma_si) - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)
        rks.append(1.0)
        rks = torch.tensor(rks, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        if self.config.solver_type == "bh1":
            b_h = hh
        elif self.config.solver_type == "bh2":
            b_h = h_phi_1
        else:
            raise NotImplementedError()

        rows, rhs, fact = [], [], 1
        for i in range(1, order + 1):
            rows.append(torch.pow(rks, i - 1))
            rhs.append(h_phi_k * fact / b_h)
            fact *= i + 1
            h_phi_k = h_phi_k / hh - 1 / fact
        mat_r = torch.stack(rows)
        vec_b = torch.tensor(rhs, device=device)
        d1s = torch.stack(d1s, dim=1) if d1s else None

        rhos = None
        if order == (1 if corrector else 2):  # simplified version
            rhos = torch.tensor([0.5], dtype=x.dtype, device=device)
        elif corrector:
            rhos = torch.linalg.solve(mat_r, vec_b).to(device).to(x.dtype)
        elif d1s is not None:
            rhos = torch.linalg.solve(mat_r[:-1, :-1], vec_b[:-1]).to(device).to(x.dtype)

        if self.predict_x0:
            base, scale = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0, alpha_t * b_h
        else:
            base, scale = alpha_t / alpha_s0 * x - sigma_t * h_phi_1 * m0, sigma_t * b_h
        res = torch.einsum("k,bkc...->bc...", rhos[:-1] if corrector else rhos, d1s) if d1s is not None else 0
        return m0, base, scale, rhos, res

    def multistep_uni_p_bh_update(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, order = _resolve_legacy_call(
            args, kwargs, "prev_timestep", "prev_timestep", [("sample", sample), ("order", order)]
        )
        if self.solver_p:
            return self.solver_p.step(model_output, self.timestep_list[-1], sample).prev_sample
        idx = self.step_index
        _, base, scale, _, pred_res = self._bh_update_terms(sample, idx + 1, idx, order, sample.device, corrector=False)
        return (base - scale * pred_res).to(sample.dtype)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        *args,
        last_sample: torch.Tensor = None,
        this_sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        required = [("last_sample", last_sample), ("this_sample", this_sample), ("order", order)]
        last_sample, this_sample, order = _resolve_legacy_call(
            args, kwargs, "this_timestep", "this_timestep", required
        )
        idx = self.step_index
        m0, base, scale, rhos_c, corr_res = self._bh_update_terms(
            last_sample, idx, idx - 1, order, this_sample.device, corrector=True
        )
        return (base - scale * (corr_res + rhos_c[-1] * (this_model_output - m0))).to(last_sample.dtype)

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.index_for_timestep
    def index_for_timestep(self, timestep, schedule_timesteps=None):
        schedule = self.timesteps if schedule_timesteps is None else schedule_timesteps
        # The very first `step` takes the second match (or the only one), so that starting in the middle of the
        # denoising schedule (e.g. image-to-image) does not skip a sigma.
        matches = (schedule == timestep).nonzero()
        if len(matches) == 0:
            return len(self.timesteps) - 1
        return matches[1].item() if len(matches) > 1 else matches[0].item()

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler._init_step_index
    def _init_step_index(self, timestep):
        if self.begin_index is None:
            if isinstance(timestep, torch.Tensor):
                timestep = timestep.to(self.timesteps.device)
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[SchedulerOutput, Tuple]:
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
            )
        if self.step_index is None:
            self._init_step_index(timestep)

        use_corrector = (
            self.step_index > 0 and self.step_index - 1 not in self.disable_corrector and self.last_sample is not None
        )
        converted = self.convert_model_output(model_output, sample=sample)
        if use_corrector:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=converted, last_sample=self.last_sample, this_sample=sample, order=self.this_order
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = converted
        self.timestep_list[-1] = timestep

        this_order = self.config.solver_order
        if self.config.lower_order_final:
            this_order = min(this_order, len(self.timesteps) - self.step_index)
        self.this_order = min(this_order, self.lower_order_nums + 1)  # warmup for multistep
        assert self.this_order > 0

        self.last_sample = sample
        # Pass the original non-converted model output, in case solver_p is used.
        prev_sample = self.multistep_uni_p_bh_update(model_output=model_output, sample=sample, order=self.this_order)
        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return SchedulerOutput(prev_sample=prev_sample) if return_dict else (prev_sample,)

    def scale_model_input(self, sample: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return sample

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.add_noise
    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        dev = original_samples.device
        sigmas = self.sigmas.to(device=dev, dtype=original_samples.dtype)
        if dev.type == "mps" and torch.is_floating_point(timesteps):
            # mps does not support float64
            schedule_timesteps = self.timesteps.to(dev, dtype=torch.float32)
            timesteps = timesteps.to(dev, dtype=torch.float32)
        else:
            schedule_timesteps = self.timesteps.to(dev)
            timesteps = timesteps.to(dev)

        # begin_index is None in training, or when the pipeline does not call set_begin_index
        if self.begin_index is None:
            step_indices = [self.index_for_timestep(t, schedule_timesteps) for t in timesteps]
        elif self.step_index is not None:  # after the first denoising step (inpainting)
            step_indices = [self.step_index] * timesteps.shape[0]
        else:  # before the first denoising step (img2img)
            step_indices = [self.begin_index] * timesteps.shape[0]

        sigma = sigmas[step_indices].flatten()
        sigma = sigma.reshape(-1, *([1] * (original_samples.ndim - 1)))
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma)
        return alpha_t * original_samples + sigma_t * noise

    def __len__(self):
        return self.config.num_train_timesteps


EntryClass = UniPCMultistepScheduler
