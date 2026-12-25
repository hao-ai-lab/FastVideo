# SPDX-License-Identifier: Apache-2.0
"""DMD2 distillation method (algorithm layer)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from fastvideo.train.methods.base import TrainingMethod, LogScalar
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.optimizer import build_optimizer_and_scheduler
from fastvideo.train.utils.config import (
    get_optional_float,
    get_optional_int,
    parse_betas,
    parse_cfg_uncond,
    parse_rollout_mode,
    uses_negative_prompt_conditioning,
    validate_text_only_rollout,
)


class DMD2Method(TrainingMethod):
    """DMD2 with a trainable student, a frozen teacher and a trainable critic."""

    _denoising_steps_user = "DMD2 distillation"

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        for role in ("student", "teacher", "critic"):
            if role not in role_models:
                raise ValueError(f"DMD2Method requires role {role!r}")
        self.teacher = role_models["teacher"]
        self.critic = role_models["critic"]

        if not self.student._trainable:
            raise ValueError("DMD2Method requires student to be trainable")
        if self.teacher._trainable:
            raise ValueError("DMD2Method requires teacher to be non-trainable")
        if not self.critic._trainable:
            raise ValueError("DMD2Method requires critic to be trainable")
        self._cfg_uncond = parse_cfg_uncond(self.method_config)
        self._rollout_mode = self._parse_rollout_mode()
        validate_text_only_rollout(getattr(self.training_config.data, "preprocessed_data_type", "t2v"),
                                   self._rollout_mode)
        set_negative_conditioning = getattr(self.student, "set_requires_negative_conditioning", None)
        if set_negative_conditioning is not None:
            set_negative_conditioning(uses_negative_prompt_conditioning(self._cfg_uncond))
        self._denoising_step_list: torch.Tensor | None = None
        self._score_min_timestep, self._score_max_timestep = self._parse_score_timestep_bounds()

        self.student.init_preprocessors(self.training_config)
        self._init_optimizers_and_schedulers()

    @property
    def _optimizer_dict(self) -> dict[str, torch.optim.Optimizer]:
        return {"student": self._student_optimizer, "critic": self._critic_optimizer}

    @property
    def _lr_scheduler_dict(self) -> dict[str, Any]:
        return {"student": self._student_lr_scheduler, "critic": self._critic_lr_scheduler}

    def single_train_step(
        self,
        batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        latents_source: Literal["data", "zeros"] = "zeros" if self._rollout_mode == "simulate" else "data"
        training_batch = self.student.prepare_batch(batch, generator=self.cuda_generator, latents_source=latents_source)
        update_student = self._should_update_student(iteration)

        latents = training_batch.latents
        generator_loss = torch.zeros((), device=latents.device, dtype=latents.dtype)
        student_ctx = None
        if update_student:
            generator_pred_x0 = self._student_rollout(training_batch, with_grad=True)
            student_ctx = (training_batch.timesteps, training_batch.attn_metadata_vsa)
            generator_loss = self._dmd_loss(generator_pred_x0, training_batch)
        fake_score_loss, critic_ctx, critic_outputs = self._critic_flow_matching_loss(training_batch)

        loss_map = {
            "total_loss": generator_loss + fake_score_loss,
            "generator_loss": generator_loss,
            "fake_score_loss": fake_score_loss,
        }
        outputs: dict[str, Any] = dict(critic_outputs)
        outputs["_fv_backward"] = {
            "update_student": update_student,
            "student_ctx": student_ctx,
            "critic_ctx": critic_ctx,
        }
        return loss_map, outputs, {"update_student": float(update_student)}

    def backward(
        self,
        loss_map: dict[str, torch.Tensor],
        outputs: dict[str, Any],
        *,
        grad_accum_rounds: int = 1,
    ) -> None:
        grad_accum_rounds = max(1, int(grad_accum_rounds))
        backward_ctx = outputs.get("_fv_backward")
        if not isinstance(backward_ctx, dict):
            super().backward(loss_map, outputs, grad_accum_rounds=grad_accum_rounds)
            return

        if backward_ctx.get("update_student", False):
            student_ctx = backward_ctx.get("student_ctx")
            if student_ctx is None:
                raise RuntimeError("Missing student backward context")
            self.student.backward(loss_map["generator_loss"], student_ctx, grad_accum_rounds=grad_accum_rounds)

        critic_ctx = backward_ctx.get("critic_ctx")
        if critic_ctx is None:
            raise RuntimeError("Missing critic backward context")
        self.critic.backward(loss_map["fake_score_loss"], critic_ctx, grad_accum_rounds=grad_accum_rounds)

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        optimizers = [self._critic_optimizer]
        if self._should_update_student(iteration):
            optimizers.append(self._student_optimizer)
        return optimizers

    def get_lr_schedulers(self, iteration: int) -> list[Any]:
        schedulers = [self._critic_lr_scheduler]
        if self._should_update_student(iteration):
            schedulers.append(self._student_lr_scheduler)
        return schedulers

    def get_grad_clip_targets(self, iteration: int) -> dict[str, torch.nn.Module]:
        targets: dict[str, torch.nn.Module] = {}
        if self._should_update_student(iteration):
            targets["student"] = self.student.transformer
        targets["critic"] = self.critic.transformer
        return targets

    def _parse_rollout_mode(self) -> Literal["simulate", "data_latent"]:
        if self.method_config.get("rollout_mode", None) is None:
            raise ValueError("method_config.rollout_mode must be set for DMD2")
        mode = parse_rollout_mode(self.method_config, where="method_config.rollout_mode")
        return "simulate" if mode == "simulate" else "data_latent"

    def _init_optimizers_and_schedulers(self) -> None:
        tc = self.training_config
        self._student_optimizer, self._student_lr_scheduler = build_optimizer_and_scheduler(
            params=[p for p in self.student.transformer.parameters() if p.requires_grad],
            optimizer_config=tc.optimizer,
            loop_config=tc.loop,
            learning_rate=float(tc.optimizer.learning_rate),
            betas=tc.optimizer.betas,
            scheduler_name=str(tc.optimizer.lr_scheduler),
        )

        # The critic has no fallback settings: method config must name them.
        critic_lr = self._critic_learning_rate()
        critic_betas = self.method_config.get("fake_score_betas", None)
        if critic_betas is None:
            raise ValueError("method.fake_score_betas must be set (e.g. [0.0, 0.999])")
        critic_betas = parse_betas(critic_betas, where="method.fake_score_betas")
        critic_sched = self.method_config.get("fake_score_lr_scheduler", None)
        if critic_sched is None:
            raise ValueError("method.fake_score_lr_scheduler must be set (e.g. 'constant')")
        self._critic_optimizer, self._critic_lr_scheduler = build_optimizer_and_scheduler(
            params=[p for p in self.critic.transformer.parameters() if p.requires_grad],
            optimizer_config=tc.optimizer,
            loop_config=tc.loop,
            learning_rate=critic_lr,
            betas=critic_betas,
            scheduler_name=str(critic_sched),
            weight_decay=self._critic_weight_decay(),
        )

    def _critic_learning_rate(self) -> float:
        lr = get_optional_float(self.method_config, "fake_score_learning_rate", where="method.fake_score_learning_rate")
        if lr is None or lr == 0.0:
            raise ValueError("method.fake_score_learning_rate must be set to a positive value")
        return lr

    def _critic_weight_decay(self) -> float | None:
        """``None`` uses ``training.optimizer.weight_decay``."""
        return None

    def _should_update_student(self, iteration: int) -> bool:
        interval = get_optional_int(self.method_config,
                                    "generator_update_interval",
                                    where="method.generator_update_interval")
        if interval is None:
            interval = 1
        return interval <= 0 or iteration % interval == 0

    def _get_denoising_step_list(self, device: torch.device) -> torch.Tensor:
        if self._denoising_step_list is not None and self._denoising_step_list.device == device:
            return self._denoising_step_list

        raw = self.method_config.get("dmd_denoising_steps", None)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"method_config.dmd_denoising_steps must be set for {self._denoising_steps_user}")
        steps = torch.tensor([int(s) for s in raw], dtype=torch.long, device=device)
        if self.method_config.get("warp_denoising_step", None):
            schedule, num_timesteps = self._warp_schedule()
            timesteps = torch.cat((schedule.to("cpu"), torch.tensor([0], dtype=torch.float32))).to(device)
            steps = timesteps[num_timesteps - steps]

        self._denoising_step_list = steps
        return steps

    def _warp_schedule(self) -> tuple[torch.Tensor, int]:
        return self.student.noise_scheduler.timesteps, 1000

    def _parse_score_timestep_bounds(self) -> tuple[int, int]:
        """Resolve the timestep window for the sampled teacher/critic score timestep.

        The student rollout schedule is controlled separately by ``dmd_denoising_steps``.
        """
        min_ratio = get_optional_float(self.method_config, "min_timestep_ratio", where="method.min_timestep_ratio")
        max_ratio = get_optional_float(self.method_config, "max_timestep_ratio", where="method.max_timestep_ratio")
        min_ratio = 0.0 if min_ratio is None else min_ratio
        max_ratio = 1.0 if max_ratio is None else max_ratio
        if not 0.0 <= min_ratio <= max_ratio <= 1.0:
            raise ValueError("method min/max_timestep_ratio must satisfy 0 <= min <= max <= 1, got "
                             f"min={min_ratio}, max={max_ratio}")
        num_timesteps = int(self.student.num_train_timesteps)
        return int(min_ratio * num_timesteps), int(max_ratio * num_timesteps)

    def _randint(self, high: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, high, [1], device=device, dtype=torch.long, generator=self.cuda_generator)

    def _noise_like(self, x: torch.Tensor) -> torch.Tensor:
        return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=self.cuda_generator)

    def _sample_score_timestep(self, device: torch.device) -> torch.Tensor:
        timestep = self._randint(int(self.student.num_train_timesteps), device)
        return self.student.shift_and_clamp_timestep(timestep).clamp(self._score_min_timestep, self._score_max_timestep)

    # Score-model hooks shared by both losses; Self-Forcing swaps in its own scheduler.

    def _draw_score_timestep(self, device: torch.device) -> torch.Tensor:
        return self._sample_score_timestep(device)

    def _score_add_noise(self, clean: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return self.student.add_noise(clean, noise, timestep)

    def _score_predict_x0(self, model: ModelBase, noisy: torch.Tensor, timestep: torch.Tensor, batch: Any, *,
                          conditional: bool) -> torch.Tensor:
        return model.predict_x0(noisy,
                                timestep,
                                batch,
                                conditional=conditional,
                                cfg_uncond=self._cfg_uncond,
                                attn_kind="dense")

    def _student_x0(self, noisy: torch.Tensor, timestep: torch.Tensor, batch: Any) -> torch.Tensor:
        return self.student.predict_x0(noisy,
                                       timestep,
                                       batch,
                                       conditional=True,
                                       cfg_uncond=self._cfg_uncond,
                                       attn_kind="vsa")

    def _student_rollout(self, batch: Any, *, with_grad: bool) -> torch.Tensor:
        latents = batch.latents
        device = latents.device
        step_list = self._get_denoising_step_list(device)
        target_idx = self._randint(len(step_list), device)
        target_timestep = step_list[target_idx]
        noise = self._noise_like(latents)

        if self._rollout_mode != "simulate":
            pred_x0 = self._student_x0(self.student.add_noise(latents, noise, target_timestep), target_timestep, batch)
            batch.dmd_latent_vis_dict["generator_timestep"] = target_timestep
            return pred_x0

        # Entry i is the student's own noisy input at step i. Every step runs
        # whatever the target, so all ranks execute the same forwards.
        noisy_inputs = [noise.clone()]
        with torch.no_grad():
            for step_idx in range(len(step_list) - 1):
                pred_clean = self._student_x0(noise, step_list[step_idx:step_idx + 1], batch)
                fresh = torch.randn(latents.shape, device=device, dtype=pred_clean.dtype, generator=self.cuda_generator)
                noise = self.student.add_noise(pred_clean, fresh, step_list[step_idx + 1:step_idx + 2])
                noisy_inputs.append(noise.clone())

        with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
            pred_x0 = self._student_x0(noisy_inputs[int(target_idx.item())], target_timestep, batch)
        batch.dmd_latent_vis_dict["generator_timestep"] = target_timestep.float().detach()
        return pred_x0

    def _critic_flow_matching_loss(self, batch: Any) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        with torch.no_grad():
            generator_pred_x0 = self._student_rollout(batch, with_grad=False)

        fake_score_timestep = self._draw_score_timestep(generator_pred_x0.device)
        noise = self._noise_like(generator_pred_x0)
        pred_noise = self.critic.predict_noise(
            self._score_add_noise(generator_pred_x0, noise, fake_score_timestep),
            fake_score_timestep,
            batch,
            conditional=True,
            cfg_uncond=self._cfg_uncond,
            attn_kind="dense",
        )
        flow_matching_loss = torch.mean((pred_noise - (noise - generator_pred_x0))**2)

        batch.fake_score_latent_vis_dict = {
            "generator_pred_video": generator_pred_x0,
            "fake_score_timestep": fake_score_timestep,
        }
        outputs = {"fake_score_latent_vis_dict": batch.fake_score_latent_vis_dict}
        return flow_matching_loss, (batch.timesteps, batch.attn_metadata), outputs

    def _dmd_loss(self, generator_pred_x0: torch.Tensor, batch: Any) -> torch.Tensor:
        guidance_scale = get_optional_float(self.method_config,
                                            "real_score_guidance_scale",
                                            where="method.real_score_guidance_scale")
        if guidance_scale is None:
            guidance_scale = 1.0

        with torch.no_grad():
            timestep = self._draw_score_timestep(generator_pred_x0.device)
            noise = self._noise_like(generator_pred_x0)
            noisy_latents = self._score_add_noise(generator_pred_x0, noise, timestep)

            faker_x0 = self._score_predict_x0(self.critic, noisy_latents, timestep, batch, conditional=True)
            real_cond_x0 = self._score_predict_x0(self.teacher, noisy_latents, timestep, batch, conditional=True)
            real_uncond_x0 = self._score_predict_x0(self.teacher, noisy_latents, timestep, batch, conditional=False)
            real_cfg_x0 = real_uncond_x0 + (real_cond_x0 - real_uncond_x0) * guidance_scale

            denom = torch.abs(generator_pred_x0 - real_cfg_x0).mean()
            grad = torch.nan_to_num((faker_x0 - real_cfg_x0) / denom)

        pred = generator_pred_x0.float()
        return 0.5 * F.mse_loss(pred, (pred - grad.float()).detach())
