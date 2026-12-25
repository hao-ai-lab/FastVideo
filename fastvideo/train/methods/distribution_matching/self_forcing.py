# SPDX-License-Identifier: Apache-2.0
"""Self-Forcing distillation method (algorithm layer)."""

from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING

import torch
import torch.distributed as dist

from fastvideo.train.models.base import CausalModelBase, ModelBase
from fastvideo.train.methods.distribution_matching.dmd2 import DMD2Method
from fastvideo.train.utils.config import (
    require_bool,
    require_non_negative_float,
    require_non_negative_int,
    require_positive_int,
)
from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import SelfForcingFlowMatchScheduler
from fastvideo.models.utils import pred_noise_to_pred_video

if TYPE_CHECKING:
    from fastvideo.pipelines import TrainingBatch


class SelfForcingMethod(DMD2Method):
    """Self-Forcing DMD2 (distribution matching) for a causal student implementing ``CausalModelBase``."""

    _denoising_steps_user = "self_forcing"

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        self._require_causal_student()
        if self._rollout_mode != "simulate":
            raise ValueError("SelfForcingMethod only supports method_config.rollout_mode='simulate'")

        mcfg = self.method_config
        self._chunk_size = require_positive_int(mcfg, "chunk_size", default=3, where="method_config.chunk_size")
        sample_type = mcfg.get("student_sample_type", "sde")
        if not isinstance(sample_type, str) or sample_type.strip().lower() not in {"sde", "ode"}:
            raise ValueError(f"method_config.student_sample_type must be one of {{sde, ode}}, got {sample_type!r}")
        self._student_sample_type: Literal["sde", "ode"] = "sde" if sample_type.strip().lower() == "sde" else "ode"
        self._same_step_across_blocks = require_bool(mcfg,
                                                     "same_step_across_blocks",
                                                     default=False,
                                                     where="method_config.same_step_across_blocks")
        self._last_step_only = require_bool(mcfg, "last_step_only", default=False, where="method_config.last_step_only")
        self._context_noise = require_non_negative_float(mcfg,
                                                         "context_noise",
                                                         default=0.0,
                                                         where="method_config.context_noise")
        self._enable_gradient_in_rollout = require_bool(mcfg,
                                                        "enable_gradient_in_rollout",
                                                        default=True,
                                                        where="method_config.enable_gradient_in_rollout")
        self._start_gradient_frame = require_non_negative_int(mcfg,
                                                              "start_gradient_frame",
                                                              default=0,
                                                              where="method_config.start_gradient_frame")

        self._sf_scheduler = SelfForcingFlowMatchScheduler(
            num_inference_steps=1000,
            num_train_timesteps=int(self.student.num_train_timesteps),
            shift=float(getattr(self.training_config.pipeline_config, "flow_shift", 0.0) or 0.0),
            sigma_min=0.0,
            extra_one_step=True,
            training=True,
        )

    def _require_causal_student(self) -> CausalModelBase:
        if not isinstance(self.student, CausalModelBase):
            raise ValueError("SelfForcingMethod requires a causal student implementing CausalModelBase.")
        return self.student

    def _warp_schedule(self) -> tuple[torch.Tensor, int]:
        return self._sf_scheduler.timesteps, int(self.student.num_train_timesteps)

    def _draw_score_timestep(self, device: torch.device) -> torch.Tensor:
        # Unlike DMD2, the min/max_timestep_ratio window is not applied here.
        return self.student.shift_and_clamp_timestep(self._randint(int(self.student.num_train_timesteps), device))

    def _score_add_noise(self, clean: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self._sf_add_noise(clean, noise, timestep)

    def _score_predict_x0(self, model: ModelBase, noisy: torch.Tensor, timestep: torch.Tensor, batch: Any, *,
                          conditional: bool) -> torch.Tensor:
        return self._predict_x0_with_scheduler(model,
                                               noisy,
                                               timestep,
                                               batch,
                                               conditional=conditional,
                                               attn_kind="dense")

    def _noise_to_x0(self, pred_noise: torch.Tensor, noisy: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return pred_noise_to_pred_video(
            pred_noise=pred_noise.flatten(0, 1),
            noise_input_latent=noisy.flatten(0, 1),
            timestep=timestep,
            scheduler=self._sf_scheduler,
        ).unflatten(0, pred_noise.shape[:2])

    def _predict_x0_with_scheduler(
        self,
        model: ModelBase,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool,
        attn_kind: Literal["dense", "vsa"],
    ) -> torch.Tensor:
        pred_noise = model.predict_noise(noisy_latents,
                                         timestep,
                                         batch,
                                         conditional=conditional,
                                         cfg_uncond=self._cfg_uncond,
                                         attn_kind=attn_kind)
        return self._noise_to_x0(pred_noise, noisy_latents, timestep)

    def _sf_add_noise(self, clean_latents: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self._sf_scheduler.add_noise(
            clean_latents.flatten(0, 1),
            noise.flatten(0, 1),
            timestep,
        ).unflatten(0, clean_latents.shape[:2])

    def _timestep_to_sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        sigmas = self._sf_scheduler.sigmas.to(device=timestep.device, dtype=torch.float32)
        timesteps = self._sf_scheduler.timesteps.to(device=timestep.device, dtype=torch.float32)
        t = timestep.to(dtype=torch.float32)
        if t.ndim == 2:
            t = t.flatten(0, 1)
        elif t.ndim != 1:
            raise ValueError(f"Invalid timestep shape: {tuple(timestep.shape)}")
        return sigmas[torch.argmin((timesteps.unsqueeze(0) - t.unsqueeze(1)).abs(), dim=1)]

    def _sample_exit_indices(self, *, num_blocks: int, num_steps: int, device: torch.device) -> list[int]:
        if num_blocks <= 0:
            return []
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")

        shape = (1 if self._same_step_across_blocks else num_blocks, )
        if dist.is_initialized() and dist.get_rank() != 0:
            indices = torch.empty(shape, dtype=torch.long, device=device)
        elif self._last_step_only:
            indices = torch.full(shape, num_steps - 1, dtype=torch.long, device=device)
        else:
            indices = torch.randint(low=0, high=num_steps, size=shape, device=device, generator=self.cuda_generator)
        if dist.is_initialized():
            dist.broadcast(indices, src=0)

        values = [int(i) for i in indices.tolist()]
        return values * num_blocks if self._same_step_across_blocks else values

    def _student_rollout(self, batch: Any, *, with_grad: bool) -> torch.Tensor:
        self._require_causal_student()
        return self._student_rollout_streaming(batch, with_grad=with_grad)

    def _student_rollout_streaming(self, batch: Any, *, with_grad: bool) -> torch.Tensor:
        student = self.student
        assert isinstance(student, CausalModelBase)
        latents = batch.latents
        if latents is None:
            raise RuntimeError("TrainingBatch.latents is required for self-forcing rollout")
        if latents.ndim != 5:
            raise ValueError(f"TrainingBatch.latents must be [B, T, C, H, W], got shape={tuple(latents.shape)}")
        batch_size, num_frames = int(latents.shape[0]), int(latents.shape[1])
        denoising_steps = self._get_denoising_step_list(latents.device)
        noise_full = torch.randn_like(latents)

        chunk = int(self._chunk_size)
        if chunk <= 0:
            raise ValueError("chunk_size must be positive")
        # The first block absorbs the frames that do not fill a whole chunk.
        num_blocks = max(num_frames // chunk, 1)
        first_end = num_frames - (num_blocks - 1) * chunk
        exit_indices = self._sample_exit_indices(num_blocks=num_blocks,
                                                 num_steps=int(denoising_steps.numel()),
                                                 device=latents.device)
        cache_tag = "pos"
        student.clear_caches(cache_tag=cache_tag)

        def predict(noisy: torch.Tensor, timestep: torch.Tensor, start: int, *, store_kv: bool) -> torch.Tensor | None:
            return student.predict_noise_streaming(noisy,
                                                   timestep,
                                                   batch,
                                                   conditional=True,
                                                   cache_tag=cache_tag,
                                                   store_kv=store_kv,
                                                   cur_start_frame=start,
                                                   cfg_uncond=self._cfg_uncond,
                                                   attn_kind="vsa")

        def predict_x0(noisy: torch.Tensor, timestep: torch.Tensor, start: int) -> torch.Tensor:
            pred_noise = predict(noisy, timestep, start, store_kv=False)
            if pred_noise is None:
                raise RuntimeError("predict_noise_streaming returned None (store_kv=False)")
            return self._noise_to_x0(pred_noise, noisy, timestep)

        denoised_blocks: list[torch.Tensor] = []
        for block_idx in range(num_blocks):
            end = first_end + block_idx * chunk
            start = 0 if block_idx == 0 else end - chunk
            if start >= end:
                break
            ones = torch.ones((batch_size, end - start), device=latents.device, dtype=torch.float32)
            noisy_block = noise_full[:, start:end]
            exit_idx = exit_indices[block_idx]

            for step_idx in range(exit_idx):
                timestep = denoising_steps[step_idx] * ones
                next_timestep = denoising_steps[step_idx + 1] * ones
                with torch.no_grad():
                    pred_x0 = predict_x0(noisy_block, timestep, start)
                if self._student_sample_type == "sde":
                    noisy_block = self._sf_add_noise(pred_x0, torch.randn_like(pred_x0), next_timestep)
                else:
                    sigma_cur = self._timestep_to_sigma(timestep).view(batch_size, end - start, 1, 1, 1)
                    sigma_next = self._timestep_to_sigma(next_timestep).view(batch_size, end - start, 1, 1, 1)
                    eps = (noisy_block - (1 - sigma_cur) * pred_x0) / sigma_cur.clamp_min(1e-8)
                    noisy_block = (1 - sigma_next) * pred_x0 + sigma_next * eps

            enable_grad = (with_grad and self._enable_gradient_in_rollout and torch.is_grad_enabled()
                           and start >= self._start_gradient_frame)
            with torch.set_grad_enabled(enable_grad):
                pred_x0 = predict_x0(noisy_block, denoising_steps[exit_idx] * ones, start)
            denoised_blocks.append(pred_x0)

            # Write the block's clean (or lightly noised) prediction into the KV cache for later blocks.
            with torch.no_grad():
                context_timestep = torch.zeros_like(ones)
                context_latents = pred_x0.detach()
                if self._context_noise > 0.0:
                    context_timestep = ones * self._context_noise
                    context_latents = self._sf_add_noise(context_latents, torch.randn_like(pred_x0), context_timestep)
                predict(context_latents, context_timestep, start, store_kv=True)

        if not denoised_blocks:
            raise RuntimeError("Self-forcing rollout produced no blocks")
        student.clear_caches(cache_tag=cache_tag)
        return torch.cat(denoised_blocks, dim=1)
