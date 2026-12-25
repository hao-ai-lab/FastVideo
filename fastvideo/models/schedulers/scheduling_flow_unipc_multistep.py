# SPDX-License-Identifier: Apache-2.0
# Copied from https://github.com/huggingface/diffusers/blob/v0.31.0/src/diffusers/schedulers/scheduling_unipc_multistep.py
# Convert unipc for flow matching
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import math
from typing import Any

import numpy as np
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import KarrasDiffusionSchedulers, SchedulerMixin, SchedulerOutput
from diffusers.utils import deprecate

from fastvideo.models.schedulers.base import BaseScheduler


class FlowUniPCMultistepScheduler(SchedulerMixin, ConfigMixin, BaseScheduler):
    _compatibles = [e.name for e in KarrasDiffusionSchedulers]
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: float | None = 1.0,
        use_dynamic_shifting=False,
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: tuple = (),
        solver_p: SchedulerMixin = None,
        timestep_spacing: str = "linspace",
        steps_offset: int = 0,
        final_sigmas_type: str | None = "zero",
        **kwargs,
    ):
        if solver_type not in ("bh1", "bh2"):
            if solver_type in ("midpoint", "heun", "logrho"):
                self.register_to_config(solver_type="bh2")
            else:
                raise NotImplementedError(f"{solver_type} is not implemented for {self.__class__}")

        self.predict_x0 = predict_x0
        self.num_inference_steps: int | None = None
        alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
        # Needed when final_sigmas_type == "sigma_min" (kept for compatibility).
        self.alphas_cumprod = torch.from_numpy(alphas).to(dtype=torch.float32)

        if not use_dynamic_shifting:  # otherwise set_timesteps shifts by the image resolution
            assert shift is not None
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.sigmas = sigmas.to("cpu")  # to avoid too much CPU/GPU communication
        self.timesteps = self.sigmas * num_train_timesteps
        self.num_train_timesteps = num_train_timesteps
        self.model_outputs: list[torch.Tensor | None] = [None] * solver_order
        self.timestep_list: list[Any | None] = [None] * solver_order
        self.lower_order_nums = 0
        self.disable_corrector = list(disable_corrector)
        self.solver_p = solver_p
        self.last_sample: torch.Tensor | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()
        BaseScheduler.__init__(self)

    @property
    def step_index(self):
        return self._step_index

    @property
    def begin_index(self):
        return self._begin_index

    def set_shift(self, shift: float) -> None:
        self.config.shift = shift

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.set_begin_index
    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    # Modified from diffusers.schedulers.scheduling_flow_match_euler_discrete.FlowMatchEulerDiscreteScheduler.set_timesteps
    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device = None,
        sigmas: list[float] | None = None,
        mu: float | None = None,
        shift: float | None = None,
        use_karras_sigmas: bool | None = None,
        use_kerras_sigma: bool | None = None,
    ):
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError(" you have to pass a value for `mu` when `use_dynamic_shifting` is set to be `True`")
        # Some external code, such as official Cosmos, uses the misspelling `use_kerras_sigma`; support both.
        if use_karras_sigmas is None and use_kerras_sigma is not None:
            use_karras_sigmas = use_kerras_sigma

        if use_karras_sigmas:
            # Match the official Cosmos EDM sampler exactly: sigma_max=200, sigma_min=0.01, rho=7 over
            # num_inference_steps + 1 points, before final_sigmas_type="zero" appends the terminal sigma.
            rho = 7.0
            ramp = np.arange(num_inference_steps + 1, dtype=np.float32) / float(num_inference_steps)
            edm = (200.0 ** (1 / rho) + ramp * (0.01 ** (1 / rho) - 200.0 ** (1 / rho))) ** rho
            sig_arr = edm / (1.0 + edm)  # EDM sigma to flow-matching sigma in [0, 1)
        elif sigmas is None:
            assert num_inference_steps is not None
            sig_arr = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
        else:
            sig_arr = sigmas if isinstance(sigmas, np.ndarray) else np.asarray(sigmas, dtype=np.float64)

        if self.config.use_dynamic_shifting:
            assert mu is not None
            sig_arr = self.time_shift(mu, 1.0, sig_arr)
        elif not use_karras_sigmas:
            s = self.config.shift if shift is None else shift
            sig_arr = s * sig_arr / (1 + (s - 1) * sig_arr)

        if self.config.final_sigmas_type == "sigma_min":
            sigma_last = ((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0]) ** 0.5
        elif self.config.final_sigmas_type == "zero":
            sigma_last = 0
        else:
            raise ValueError(
                f"`final_sigmas_type` must be one of 'zero', or 'sigma_min', but got {self.config.final_sigmas_type}"
            )

        ts_arr = sig_arr * self.config.num_train_timesteps
        self.sigmas = torch.from_numpy(np.concatenate((sig_arr, [sigma_last])).astype(np.float32)).to("cpu")
        self.timesteps = torch.from_numpy(ts_arr).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(ts_arr)
        self.model_outputs = [None] * self.config.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        if self.solver_p:
            self.solver_p.set_timesteps(self.num_inference_steps, device=device)
        self._step_index = None
        self._begin_index = None

    # "Dynamic thresholding" from https://arxiv.org/abs/2205.11487
    # Copied from diffusers.schedulers.scheduling_ddpm.DDPMScheduler._threshold_sample
    def _threshold_sample(self, sample: torch.Tensor) -> torch.Tensor:
        orig_dtype = sample.dtype
        bsz, ch, *rest = sample.shape
        # Upcast for the quantile; clamp is not implemented for cpu half either.
        x = sample.float() if orig_dtype not in (torch.float32, torch.float64) else sample
        flat = x.reshape(bsz, ch * np.prod(rest))
        s = torch.quantile(flat.abs(), self.config.dynamic_thresholding_ratio, dim=1)
        s = s.clamp(min=1, max=self.config.sample_max_value).unsqueeze(1)
        return (flat.clamp(-s, s) / s).reshape(bsz, ch, *rest).to(orig_dtype)

    # Copied from diffusers.schedulers.scheduling_flow_match_euler_discrete.FlowMatchEulerDiscreteScheduler._sigma_to_t
    def _sigma_to_t(self, sigma):
        return sigma * self.config.num_train_timesteps

    def _sigma_to_alpha_sigma_t(self, sigma) -> tuple[Any, Any]:
        return 1 - sigma, sigma

    # Copied from diffusers.schedulers.scheduling_flow_match_euler_discrete.set_timesteps
    def time_shift(self, mu: float, sigma: float, t: torch.Tensor):
        exp_mu = math.exp(mu)
        return exp_mu / (exp_mu + (1 / t - 1) ** sigma)

    def convert_model_output(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        timestep = args[0] if len(args) > 0 else kwargs.pop("timestep", None)
        if sample is None:
            if len(args) > 1:
                sample = args[1]
            else:
                raise ValueError("missing `sample` as a required keyword argument")
        if timestep is not None:
            deprecate(
                "timesteps",
                "1.0.0",
                "Passing `timesteps` is deprecated and has no effect as model output conversion is now handled via an internal counter `self.step_index`",
            )
        sigma_t = self.sigmas[self.step_index]
        if self.config.prediction_type != "flow_prediction":
            raise ValueError(
                f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample`,"
                " `v_prediction` or `flow_prediction` for the UniPCMultistepScheduler."
            )

        if self.predict_x0:
            x0 = sample - sigma_t * model_output
            return self._threshold_sample(x0) if self.config.thresholding else x0

        if self.config.thresholding:
            return model_output + self._threshold_sample(sample - sigma_t * model_output)
        return sample - (1 - sigma_t) * model_output

    def _log_snr(self, sigma_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha, sig = self._sigma_to_alpha_sigma_t(sigma_val)
        eps = 1e-12  # numerical safety
        lam = torch.log(torch.clamp(alpha, min=eps)) - torch.log(torch.clamp(sig, min=eps))
        return alpha, sig, lam

    def _bh_update_terms(
        self,
        x: torch.Tensor,
        idx_t: int,
        idx_s0: int,
        order: int,
        device: torch.device,
        corrector: bool,
    ) -> tuple[Any, ...]:
        """The parts UniP and UniC share. Keep the order of the tensor operations: autograd sums gradients by it."""
        m0 = self.model_outputs[-1]
        sigma_t, sigma_s0 = self.sigmas[idx_t], self.sigmas[idx_s0]
        alpha_t, sigma_t, lam_t = self._log_snr(sigma_t)
        alpha_s0, sigma_s0, lam_s0 = self._log_snr(sigma_s0)
        h = lam_t - lam_s0

        rks_list: list[Any] = []
        d1_list: list[torch.Tensor] = []
        for i in range(1, order):
            mi = self.model_outputs[-(i + 1)]
            _, _, lam_si = self._log_snr(self.sigmas[idx_s0 - i])
            rk = (lam_si - lam_s0) / h
            rks_list.append(rk)
            assert mi is not None
            d1_list.append((mi - m0) / rk)  # type: ignore[operator]
        rks_list.append(1.0)
        rks = torch.tensor(rks_list, device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        if self.config.solver_type == "bh1":
            bh = hh
        elif self.config.solver_type == "bh2":
            bh = h_phi_1
        else:
            raise NotImplementedError

        rows = []
        rhs = []
        fact = 1
        for i in range(1, order + 1):
            rows.append(torch.pow(rks, i - 1))
            rhs.append(h_phi_k * fact / bh)
            fact *= i + 1
            h_phi_k = h_phi_k / hh - 1 / fact
        R = torch.stack(rows)
        b_vec = torch.tensor(rhs, device=device)
        d1s = torch.stack(d1_list, dim=1) if d1_list else None
        del d1_list

        rhos = None
        if order == (1 if corrector else 2):  # simplified version
            rhos = torch.tensor([0.5], dtype=x.dtype, device=device)
        elif corrector:
            rhos = torch.linalg.solve(R, b_vec).to(device).to(x.dtype)
        elif d1s is not None:
            rhos = torch.linalg.solve(R[:-1, :-1], b_vec[:-1]).to(device).to(x.dtype)

        if self.predict_x0:
            base, scale = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0, alpha_t * bh
        else:
            base, scale = alpha_t / alpha_s0 * x - sigma_t * h_phi_1 * m0, sigma_t * bh
        res = torch.einsum("k,bkc...->bc...", rhos[:-1] if corrector else rhos, d1s) if d1s is not None else 0
        return m0, base, scale, rhos, res

    def multistep_uni_p_bh_update(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        order: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        prev_timestep = args[0] if len(args) > 0 else kwargs.pop("prev_timestep", None)
        if sample is None:
            if len(args) > 1:
                sample = args[1]
            else:
                raise ValueError(" missing `sample` as a required keyword argument")
        if order is None:
            if len(args) > 2:
                order = args[2]
            else:
                raise ValueError(" missing `order` as a required keyword argument")
        if prev_timestep is not None:
            deprecate(
                "prev_timestep",
                "1.0.0",
                "Passing `prev_timestep` is deprecated and has no effect as model output conversion is now handled via an internal counter `self.step_index`",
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
        order: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        this_timestep = args[0] if len(args) > 0 else kwargs.pop("this_timestep", None)
        if last_sample is None:
            if len(args) > 1:
                last_sample = args[1]
            else:
                raise ValueError(" missing`last_sample` as a required keyword argument")
        if this_sample is None:
            if len(args) > 2:
                this_sample = args[2]
            else:
                raise ValueError(" missing`this_sample` as a required keyword argument")
        if order is None:
            if len(args) > 3:
                order = args[3]
            else:
                raise ValueError(" missing`order` as a required keyword argument")
        if this_timestep is not None:
            deprecate(
                "this_timestep",
                "1.0.0",
                "Passing `this_timestep` is deprecated and has no effect as model output conversion is now handled via an internal counter `self.step_index`",
            )

        idx = self.step_index
        m0, base, scale, rhos_c, corr_res = self._bh_update_terms(
            last_sample, idx, idx - 1, order, this_sample.device, corrector=True
        )
        return (base - scale * (corr_res + rhos_c[-1] * (this_model_output - m0))).to(last_sample.dtype)

    def index_for_timestep(self, timestep, schedule_timesteps=None) -> int:
        sched = self.timesteps if schedule_timesteps is None else schedule_timesteps
        # The very first `step` takes the second match (or the only one), so that starting in the middle of the
        # denoising schedule (e.g. image-to-image) does not skip a sigma.
        hits = (sched == timestep).nonzero()
        return hits[1 if len(hits) > 1 else 0].item()

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler._init_step_index
    def _init_step_index(self, timestep) -> None:
        if self.begin_index is not None:
            self._step_index = self._begin_index
            return
        t = timestep.to(self.timesteps.device) if isinstance(timestep, torch.Tensor) else timestep
        self._step_index = self.index_for_timestep(t)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | torch.Tensor,
        sample: torch.Tensor,
        return_dict: bool = True,
        generator=None,
    ) -> SchedulerOutput | tuple:
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
            )
        if self.step_index is None:
            self._init_step_index(timestep)
        assert self._step_index is not None

        use_corr = (
            self._step_index > 0
            and (self._step_index - 1) not in self.disable_corrector
            and self.last_sample is not None
        )
        converted = self.convert_model_output(model_output, sample=sample)
        if use_corr:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=converted,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = converted
        self.timestep_list[-1] = timestep

        cap = (
            min(self.config.solver_order, len(self.timesteps) - self._step_index)
            if self.config.lower_order_final
            else self.config.solver_order
        )
        self.this_order: int = min(cap, self.lower_order_nums + 1)  # warmup for multistep
        assert self.this_order > 0

        self.last_sample = sample
        # Pass the original non-converted model output, in case solver_p is used.
        prev = self.multistep_uni_p_bh_update(model_output=model_output, sample=sample, order=self.this_order)
        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return SchedulerOutput(prev_sample=prev) if return_dict else (prev,)

    def scale_model_input(self, sample: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return sample

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.add_noise
    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        sigmas = self.sigmas.to(device=original_samples.device, dtype=original_samples.dtype)
        if original_samples.device.type == "mps" and torch.is_floating_point(timesteps):
            # mps does not support float64
            sched_ts = self.timesteps.to(original_samples.device, dtype=torch.float32)
            ts = timesteps.to(original_samples.device, dtype=torch.float32)
        else:
            sched_ts = self.timesteps.to(original_samples.device)
            ts = timesteps.to(original_samples.device)

        # begin_index is None in training, or when the pipeline does not call set_begin_index
        if self.begin_index is None:
            indices = [self.index_for_timestep(t, sched_ts) for t in ts]
        elif self.step_index is not None:  # after the first denoising step (inpainting)
            indices = [self.step_index] * ts.shape[0]
        else:  # before the first denoising step (img2img)
            indices = [self.begin_index] * ts.shape[0]

        sig = sigmas[indices].flatten()
        sig = sig.reshape(-1, *([1] * (original_samples.ndim - 1)))
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sig)
        return alpha_t * original_samples + sigma_t * noise

    def __len__(self):
        return self.config.num_train_timesteps


EntryClass = FlowUniPCMultistepScheduler
