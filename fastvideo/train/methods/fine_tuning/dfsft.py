# SPDX-License-Identifier: Apache-2.0
"""Diffusion-forcing SFT method (DFSFT; algorithm layer)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F

from fastvideo.train.methods.base import LogScalar, TrainingMethod
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.optimizer import build_optimizer_and_scheduler


class DiffusionForcingSFTMethod(TrainingMethod):
    """Diffusion-forcing SFT (DFSFT): train only ``student`` with inhomogeneous timesteps."""

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        if "student" not in role_models:
            raise ValueError("DFSFT requires role 'student'")
        if not self.student._trainable:
            raise ValueError("DFSFT requires student to be trainable")
        self._attn_kind: Literal["dense", "vsa"] = self._infer_attn_kind()
        self._chunk_size = self._parse_chunk_size(self.method_config.get("chunk_size"))
        self._timestep_index_range = self._parse_timestep_index_range()
        self._training_weights = self._build_training_weights()
        self.student.init_preprocessors(self.training_config)

        tc = self.training_config
        lr = float(tc.optimizer.learning_rate)
        if lr <= 0.0:
            raise ValueError("training.learning_rate must be > 0 for dfsft")
        self._student_optimizer, self._student_lr_scheduler = build_optimizer_and_scheduler(
            params=[p for p in self.student.transformer.parameters() if p.requires_grad],
            optimizer_config=tc.optimizer,
            loop_config=tc.loop,
            learning_rate=lr,
            betas=tc.optimizer.betas,
            scheduler_name=str(tc.optimizer.lr_scheduler))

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
        clean = training_batch.latents
        if clean is None:
            raise RuntimeError("prepare_batch() must set TrainingBatch.latents")
        if not torch.is_tensor(clean):
            raise TypeError("TrainingBatch.latents must be a torch.Tensor")
        if clean.ndim != 5:
            raise ValueError(f"TrainingBatch.latents must be [B, T, C, H, W], got shape={tuple(clean.shape)}")
        batch_size, num_latents = int(clean.shape[0]), int(clean.shape[1])

        expected_chunk = getattr(self.student.transformer, "num_frame_per_block", None)
        if expected_chunk is not None and int(expected_chunk) != self._chunk_size:
            raise ValueError("DFSFT chunk_size must match transformer.num_frame_per_block for causal training "
                             f"(got {self._chunk_size}, expected {expected_chunk}).")

        indices = self._sample_t_inhom_indices(batch_size=batch_size, num_latents=num_latents, device=clean.device)
        sp_group = getattr(self.student, "sp_group", None)
        if (int(self.training_config.distributed.sp_size) > 1 and sp_group is not None
                and hasattr(sp_group, "broadcast")):
            sp_group.broadcast(indices, src=0)

        scheduler = self.student.noise_scheduler
        if scheduler is None:
            raise ValueError("DFSFT requires student.noise_scheduler")
        schedule_timesteps = scheduler.timesteps.to(device=clean.device, dtype=torch.float32)
        schedule_sigmas = scheduler.sigmas.to(device=clean.device, dtype=clean.dtype)
        t_inhom = schedule_timesteps[indices]
        # Override prepare_batch's homogeneous timesteps so that set_forward_context (in predict_noise and
        # backward) receives the correct per-chunk timesteps.
        training_batch.timesteps = t_inhom

        noise = getattr(training_batch, "noise", None)
        if noise is None:
            noise = torch.randn_like(clean)
        elif not torch.is_tensor(noise):
            raise TypeError("TrainingBatch.noise must be a torch.Tensor when set")
        else:
            noise = noise.permute(0, 2, 1, 3, 4).to(dtype=clean.dtype)

        noisy = self.student.add_noise(clean, noise, t_inhom.flatten())
        pred = self._predict_noise(noisy, t_inhom, training_batch, clean)
        if bool(self.training_config.model.precondition_outputs):
            pred, target = noisy - pred * schedule_sigmas[indices][..., None, None, None], clean
        else:
            target = noise - clean
        per_frame_loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(2, 3, 4))
        weight = self._training_weights.to(clean.device)[indices].reshape(batch_size, num_latents)
        loss = (per_frame_loss * weight).mean()

        attn_metadata = training_batch.attn_metadata_vsa if self._attn_kind == "vsa" else training_batch.attn_metadata
        return {"total_loss": loss, "dfsft_loss": loss}, {"_fv_backward": (training_batch.timesteps, attn_metadata)}, {}

    def _predict_noise(self, noisy_latents: torch.Tensor, timestep: torch.Tensor, training_batch: Any,
                       clean_latents: torch.Tensor) -> torch.Tensor:
        # clean_latents is unused here; the teacher-forcing subclass overrides this to pass clean_x.
        return self.student.predict_noise(noisy_latents,
                                          timestep,
                                          training_batch,
                                          conditional=True,
                                          attn_kind=self._attn_kind)

    def backward(self,
                 loss_map: dict[str, torch.Tensor],
                 outputs: dict[str, Any],
                 *,
                 grad_accum_rounds: int = 1) -> None:
        grad_accum_rounds = max(1, int(grad_accum_rounds))
        ctx = outputs.get("_fv_backward")
        if ctx is None:
            super().backward(loss_map, outputs, grad_accum_rounds=grad_accum_rounds)
        else:
            self.student.backward(loss_map["total_loss"], ctx, grad_accum_rounds=grad_accum_rounds)

    def _parse_chunk_size(self, raw: Any) -> int:
        if raw in (None, ""):
            return 3
        blank = isinstance(raw, str) and not raw.strip()
        message = f"method_config.chunk_size must be an int, got {'empty string' if blank else type(raw).__name__}"
        if blank or isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
            raise ValueError(message)
        try:
            value = int(raw)
        except (TypeError, ValueError) as e:
            raise ValueError(message) from e
        if value <= 0:
            raise ValueError("method_config.chunk_size must be > 0")
        return value

    def _parse_ratio(self, key: str, default: float) -> float:
        raw = self.method_config.get(key)
        if raw in (None, ""):
            return default
        if not isinstance(raw, bool) and (isinstance(raw, int | float) or (isinstance(raw, str) and raw.strip())):
            return float(raw)
        raise ValueError(f"method.{key} must be a number/string, got {type(raw).__name__}")

    def _parse_timestep_index_range(self) -> tuple[int, int]:
        scheduler = self.student.noise_scheduler
        if scheduler is None:
            raise ValueError("DFSFT requires student.noise_scheduler")
        num_steps = int(getattr(scheduler, "config", scheduler).num_train_timesteps)
        min_ratio = self._parse_ratio("min_timestep_ratio", 0.0)
        max_ratio = self._parse_ratio("max_timestep_ratio", 1.0)
        if not (0.0 <= min_ratio <= 1.0 and 0.0 <= max_ratio <= 1.0):
            raise ValueError(f"DFSFT timestep ratios must be in [0,1], got min={min_ratio}, max={max_ratio}")
        if max_ratio < min_ratio:
            raise ValueError("method_config.max_timestep_ratio must be >= min_timestep_ratio")
        min_index = max(0, min(int(min_ratio * num_steps), num_steps - 1))
        max_index = max(0, min(int(max_ratio * num_steps), num_steps - 1))
        if max_index <= min_index:
            max_index = min(num_steps - 1, min_index + 1)
        return min_index, max_index + 1

    def _sample_t_inhom_indices(self, *, batch_size: int, num_latents: int, device: torch.device) -> torch.Tensor:
        low, high = self._timestep_index_range
        chunk_indices = torch.randint(low=low,
                                      high=high,
                                      size=(batch_size, (num_latents + self._chunk_size - 1) // self._chunk_size),
                                      device=device,
                                      dtype=torch.long,
                                      generator=self.cuda_generator)
        return chunk_indices.repeat_interleave(self._chunk_size, dim=1)[:, :num_latents]

    def _build_training_weights(self) -> torch.Tensor:
        """Gaussian weighting over timestep indices, emphasizing mid-noise; matches Causal-Forcing's bsmntw."""
        scheduler = self.student.noise_scheduler
        if scheduler is None:
            raise ValueError("DFSFT requires student.noise_scheduler")
        n = float(len(scheduler.timesteps))
        y = torch.exp(-2 * ((torch.arange(n, dtype=torch.float32) - n / 2) / n)**2)
        y_shifted = y - y.min()
        return y_shifted * (n / y_shifted.sum())
