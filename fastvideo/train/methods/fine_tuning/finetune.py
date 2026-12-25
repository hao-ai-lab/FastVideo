# SPDX-License-Identifier: Apache-2.0
"""Supervised finetuning method (algorithm layer)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from fastvideo.train.methods.base import LogScalar, TrainingMethod
from fastvideo.train.models.base import ModelBase, NoisePrediction
from fastvideo.train.utils.optimizer import build_optimizer_and_scheduler, seed_adamw_parameter_state


def _flow_mse(precondition_outputs: bool, prediction: torch.Tensor, clean: torch.Tensor, noisy: torch.Tensor,
              noise: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    if precondition_outputs:
        return F.mse_loss((noisy - prediction * sigmas).float(), clean.float())
    return F.mse_loss(prediction.float(), (noise - clean).float())


def _compute_finetune_loss_map(prediction: NoisePrediction, clean_video_latents: torch.Tensor,
                               noisy_video_latents: torch.Tensor, video_noise: torch.Tensor, video_sigmas: torch.Tensor,
                               training_batch: Any, *, precondition_outputs: bool) -> dict[str, torch.Tensor]:
    """Compute supervised flow-matching losses for one or two modalities.

    A tensor prediction is video-only. An ordered ``(video, audio)`` prediction uses each modality's independently
    shifted noise level and sums both mean-squared errors so one backward pass trains both output branches.
    """
    video = (clean_video_latents, noisy_video_latents, video_noise, video_sigmas)
    if isinstance(prediction, torch.Tensor):
        loss = _flow_mse(precondition_outputs, prediction, *video)
        return {"total_loss": loss, "finetune_loss": loss}
    if len(prediction) != 2:
        raise ValueError("A multimodal prediction must contain video and audio tensors")
    names = ("audio_latents", "audio_noisy_model_input", "audio_noise", "audio_sigmas")
    audio = [getattr(training_batch, name) for name in names]
    missing = [name for name, value in zip(names, audio, strict=True) if value is None]
    if missing:
        raise RuntimeError("prepare_batch() must set " + ", ".join(f"TrainingBatch.{name}" for name in missing))
    assert all(isinstance(value, torch.Tensor) for value in audio)
    video_loss = _flow_mse(precondition_outputs, prediction[0], *video)
    audio_loss = _flow_mse(precondition_outputs, prediction[1], *audio)
    total_loss = video_loss + audio_loss
    return {
        "total_loss": total_loss,
        "finetune_loss": total_loss,
        "video_finetune_loss": video_loss,
        "audio_finetune_loss": audio_loss,
    }


class FineTuneMethod(TrainingMethod):
    """Supervised finetuning: only ``student`` participates."""

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        if "student" not in role_models:
            raise ValueError("FineTuneMethod requires role 'student'")
        if not self.student._trainable:
            raise ValueError("FineTuneMethod requires student to be trainable")
        self._attn_kind: Literal["dense", "vsa"] = self._infer_attn_kind()
        self.student.init_preprocessors(self.training_config)

        tc = self.training_config
        lr = float(tc.optimizer.learning_rate)
        if lr <= 0.0:
            raise ValueError("training.learning_rate must be > 0 for finetune")
        self._student_optimizer, self._student_lr_scheduler = build_optimizer_and_scheduler(
            params=[p for p in self.student.transformer.parameters() if p.requires_grad],
            optimizer_config=tc.optimizer,
            loop_config=tc.loop,
            learning_rate=lr,
            betas=tc.optimizer.betas,
            scheduler_name=str(tc.optimizer.lr_scheduler))
        owned = {p for group in self._student_optimizer.param_groups for p in group["params"]}
        for parameter in self.student.eager_optimizer_state_parameters():
            if parameter not in owned:
                raise ValueError("An eager optimizer-state parameter is not owned by the student optimizer")
            seed_adamw_parameter_state(self._student_optimizer, parameter)

    @property
    def _optimizer_dict(self) -> dict[str, Any]:
        return {"student": self._student_optimizer}

    @property
    def _lr_scheduler_dict(self) -> dict[str, Any]:
        return {"student": self._student_lr_scheduler}

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        return [self._student_optimizer]

    def get_lr_schedulers(self, iteration: int) -> list[Any]:
        return [self._student_lr_scheduler]

    def single_train_step(self, batch: dict[str, Any],
                          iteration: int) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        training_batch = self.student.prepare_batch(batch, generator=self.cuda_generator, latents_source="data")
        for name in ("latents", "noisy_model_input", "noise", "sigmas", "timesteps"):
            if getattr(training_batch, name) is None:
                raise RuntimeError(f"prepare_batch() must set TrainingBatch.{name}")
        clean_latents = training_batch.latents
        noisy_latents = training_batch.noisy_model_input.permute(0, 2, 1, 3, 4)
        noise = training_batch.noise.permute(0, 2, 1, 3, 4)
        sigmas = training_batch.sigmas
        pred = self.student.predict_noise(noisy_latents,
                                          training_batch.timesteps,
                                          training_batch,
                                          conditional=True,
                                          attn_kind=self._attn_kind)
        loss_map = _compute_finetune_loss_map(pred,
                                              clean_latents,
                                              noisy_latents,
                                              noise,
                                              sigmas,
                                              training_batch,
                                              precondition_outputs=bool(
                                                  self.training_config.model.precondition_outputs))
        attn_metadata = training_batch.attn_metadata_vsa if self._attn_kind == "vsa" else training_batch.attn_metadata
        # The forward context lets model-specific backward methods restore activation-checkpoint metadata.
        return loss_map, {"_fv_backward": (training_batch.timesteps, attn_metadata)}, {}

    def backward(self,
                 loss_map: dict[str, torch.Tensor],
                 outputs: dict[str, Any],
                 *,
                 grad_accum_rounds: int = 1) -> None:
        """Delegate to ``ModelBase.backward`` so each model restores its forward context before gradient sync."""
        grad_accum_rounds = max(1, int(grad_accum_rounds))
        ctx = outputs.get("_fv_backward")
        if ctx is None:
            super().backward(loss_map, outputs, grad_accum_rounds=grad_accum_rounds)
        else:
            self.student.backward(loss_map["total_loss"], ctx, grad_accum_rounds=grad_accum_rounds)
