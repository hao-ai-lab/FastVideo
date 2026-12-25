# SPDX-License-Identifier: Apache-2.0
"""AnyFlow on-policy distillation method.

Stage 2 of the AnyFlow two-stage recipe. Continues from a pretrained
flow-map student and refines it via distribution-matching distillation
(DMD2) where the student is rolled out for ``student_sample_steps``
Euler-flow steps from pure noise. One randomly-chosen step in the
rollout is gradient-enabled (and broadcast across ranks so every worker
agrees on which step to gradient-enable); the rest run under
``torch.no_grad``.

Inherits ``DMD2Method`` for the alternating student / critic update
machinery and the existing DMD VSD-with-fake-score loss. Overrides
``_student_rollout`` to drive the multi-step Euler-flow rollout with
``r = t_next`` (mean-velocity sampling — matches the AnyFlow paper's
``WanAnyFlowPipeline.training_rollout`` with ``use_mean_velocity=True``).

Reference: ``pipeline_wan_anyflow.py::training_rollout`` in
NVlabs/AnyFlow at commit ``549236a``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from fastvideo.train.methods.distribution_matching.dmd2 import DMD2Method
from fastvideo.train.utils.config import get_optional_float, get_optional_int


class AnyFlowMethod(DMD2Method):
    """AnyFlow on-policy distillation (multi-step rollout)."""

    def __init__(self, *, cfg: Any, role_models: dict[str, Any]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        mcfg = self.method_config

        student_sample_steps = get_optional_int(mcfg, "student_sample_steps", where="method.student_sample_steps")
        if student_sample_steps is None:
            student_sample_steps = 4
        if student_sample_steps <= 0:
            raise ValueError(f"method.student_sample_steps must be positive, got {student_sample_steps}")
        self._student_sample_steps = student_sample_steps

        self._use_mean_velocity = mcfg.get("use_mean_velocity", True)
        if not isinstance(self._use_mean_velocity, bool):
            raise ValueError(f"method.use_mean_velocity must be a bool, got {type(self._use_mean_velocity).__name__}")

        # Optional pinned rollout schedule (descending, absolute t-units).
        # Falls back to dmd_denoising_steps when absent.
        raw_t_list = mcfg.get("t_list_override", None)
        self._t_list_override: list[float] | None = None
        if raw_t_list is not None:
            if not isinstance(raw_t_list, list) or not raw_t_list:
                raise ValueError("method.t_list_override must be a non-empty list of "
                                 f"floats when set, got {raw_t_list!r}")
            t_list = [float(x) for x in raw_t_list]
            if any(cur < nxt for cur, nxt in zip(t_list, t_list[1:], strict=False)):
                raise ValueError(f"method.t_list_override must be descending, got {t_list!r}")
            self._t_list_override = t_list

        # Scoring conditioning: AnyFlow scores against r=0 for the DMD branch.
        score_r_raw = mcfg.get("dmd_score_r_value", 0.0)
        try:
            self._dmd_score_r = float(score_r_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"method.dmd_score_r_value must be numeric, got {score_r_raw!r}") from exc

        guidance = get_optional_float(mcfg, "real_score_guidance_scale", where="method.real_score_guidance_scale")
        self._real_score_guidance = guidance if guidance is not None else 1.0

    def _get_rollout_schedule(self, *, device: torch.device) -> torch.Tensor:
        """Descending rollout schedule of ``num_steps + 1`` absolute timesteps.

        ``method.t_list_override`` is used verbatim; otherwise
        ``method.dmd_denoising_steps`` gains a final 0 boundary if it lacks one.
        """
        if self._t_list_override is not None:
            return torch.tensor(self._t_list_override, device=device, dtype=torch.float32)

        steps = self._get_denoising_step_list(device).to(dtype=torch.float32)
        if float(steps[-1].item()) != 0.0:
            steps = torch.cat([steps, torch.zeros(1, device=device, dtype=torch.float32)])
        return steps

    def _broadcast_grad_step_index(self, num_steps: int, *, device: torch.device) -> int:
        """Pick the gradient-enabled rollout step, broadcast from rank 0 so every worker agrees."""
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if dist.is_initialized() and dist.get_rank() != 0:
            idx_tensor = torch.empty((1, ), dtype=torch.long, device=device)
        else:
            idx_tensor = torch.randint(0,
                                       num_steps, (1, ),
                                       device=device,
                                       dtype=torch.long,
                                       generator=self.cuda_generator)
        if dist.is_initialized():
            dist.broadcast(idx_tensor, src=0)
        return int(idx_tensor.item())

    def _student_rollout(self, batch: Any, *, with_grad: bool) -> torch.Tensor:
        """Multi-step Euler-flow rollout from pure noise.

        Returns ``x`` right after the chosen gradient step, or after the last
        step if ``with_grad`` is False (the critic path).
        """
        latents = batch.latents
        if latents is None or latents.ndim != 5:
            raise RuntimeError("AnyFlow on-policy rollout requires TrainingBatch.latents "
                               "of shape [B, T, C, H, W] for shape templating")
        device = latents.device
        schedule = self._get_rollout_schedule(device=device)
        num_steps = int(schedule.numel()) - 1
        if num_steps <= 0:
            raise RuntimeError(f"rollout schedule must have at least two entries (got {num_steps + 1})")
        if num_steps > self._student_sample_steps:
            # Trim to the configured cap, keeping the last (=0) boundary.
            schedule = torch.cat([schedule[:self._student_sample_steps], schedule[-1:]], dim=0)
            num_steps = self._student_sample_steps

        grad_step = self._broadcast_grad_step_index(num_steps, device=device) if with_grad else -1

        n_train = float(self.student.num_train_timesteps)
        x = self._noise_like(latents)
        grad_x: torch.Tensor | None = None
        batch_size = int(latents.shape[0])

        for i in range(num_steps):
            t_cur = schedule[i].expand(batch_size)
            t_next = schedule[i + 1].expand(batch_size)
            with torch.set_grad_enabled(i == grad_step):
                v = self.student.predict_velocity_with_r(
                    x,
                    t_cur,
                    t_next if self._use_mean_velocity else t_cur,
                    batch,
                    conditional=True,
                    cfg_uncond=self._cfg_uncond,
                    attn_kind="vsa",
                )
            # Euler step in absolute units: x <- x - ((t_cur - t_next) / N) * v.
            x = x - ((t_cur - t_next) / n_train).view(-1, *[1] * (x.ndim - 1)) * v
            if i == grad_step:
                grad_x = x

        if hasattr(batch, "dmd_latent_vis_dict"):
            batch.dmd_latent_vis_dict["generator_timestep"] = schedule[-1].detach().clone()
        return x if grad_x is None else grad_x
