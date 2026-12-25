# SPDX-License-Identifier: Apache-2.0
"""Packed distribution-matching objectives for parallel-decoding students.

These hooks normalize video and audio independently over real latent scalars,
carry batch-local backward contexts, and alternate critic/student optimization.
They are isolated from DMD2's existing public loss, sampling, and update contract.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as F

from fastvideo.train.methods.base import LogScalar
from fastvideo.train.methods.distribution_matching.dmd2 import DMD2Method
from fastvideo.train.methods.trajectory_matching.pdd_core import (
    latent_loss_region,
    latent_loss_valid_mask,
    validate_latent_loss_regions,
)
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.config import get_optional_float, get_optional_int, parse_rollout_mode


class PackedDMDMixin(DMD2Method):
    """DMPDD score losses and alternating role updates, shared with its PDD walk."""

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        self._score_timestep_shift = self._float_option("score_timestep_shift", 1.0)
        if self._score_timestep_shift <= 0.0:
            raise ValueError(f"method.score_timestep_shift must be > 0, got {self._score_timestep_shift}")
        self._score_timestep_warp_max = self._parse_score_timestep_warp_max()
        self._score_timestep_continuous = self.method_config.get("score_timestep_continuous", False)
        if not isinstance(self._score_timestep_continuous, bool):
            raise ValueError("method.score_timestep_continuous must be a bool, "
                             f"got {type(self._score_timestep_continuous).__name__}")
        self._fake_score_loss_space = self._parse_fake_score_loss_space()
        self._fake_score_guidance_scale = self._parse_fake_score_guidance_scale()
        self._fake_score_cfg_dropout_rate = self._parse_fake_score_cfg_dropout_rate()
        self._dmd_real_uncond_forwards = 0
        self._dmd_fake_uncond_forwards = 0

    @abstractmethod
    def single_train_step(
        self,
        batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        """Supply a packed generator walk with one active role per update.

        DMD2's own step must not be combined with these alternating-role
        losses and backward contexts.
        """
        raise NotImplementedError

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
            role, model, loss_key = "student", self.student, "generator_loss"
        else:
            role, model, loss_key = "critic", self.critic, "fake_score_loss"
        ctx = backward_ctx.get(f"{role}_ctx")
        if ctx is None:
            raise RuntimeError(f"Missing {role} backward context")
        loss = loss_map[loss_key]
        loss_scale = float(backward_ctx.get("sequence_packing_loss_scale", 1.0))
        if loss_scale != 1.0:
            loss = loss * loss_scale
        model.backward(loss, ctx, grad_accum_rounds=grad_accum_rounds)

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        return [self._student_optimizer if self._should_update_student(iteration) else self._critic_optimizer]

    def get_lr_schedulers(self, iteration: int) -> list[Any]:
        return [self._student_lr_scheduler if self._should_update_student(iteration) else self._critic_lr_scheduler]

    def _parse_rollout_mode(self) -> Literal["simulate", "data_latent"]:
        return "simulate" if parse_rollout_mode(self.method_config) == "simulate" else "data_latent"

    def _critic_learning_rate(self) -> float:
        lr = super()._critic_learning_rate()
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("method.fake_score_learning_rate must be set to a positive value")
        return lr

    def _critic_weight_decay(self) -> float:
        weight_decay = self._float_option("fake_score_weight_decay", float(self.training_config.optimizer.weight_decay))
        if not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("method.fake_score_weight_decay must be non-negative")
        return weight_decay

    @staticmethod
    def _add_noise_for_batch(
        model: ModelBase,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
        batch: Any,
    ) -> torch.Tensor:
        hook = getattr(model, "add_noise_for_batch", None)
        if hook is not None and batch is not None:
            return hook(clean_latents, noise, timestep, batch)
        return model.add_noise(clean_latents, noise, timestep)

    def _modality_slices(
        self,
        batch: Any,
        *,
        valid: torch.Tensor | None = None,
    ) -> tuple[tuple[str, slice], ...] | None:
        """Return real scalar-column slices for independent modality reductions.

        Validate against the scalar latent layout, not joint transformer rows:
        the two coordinates have different video/audio patch widths.
        """
        batch_getter = getattr(self.student, "modality_slices_for_batch", None)
        if batch_getter is not None:
            slices = tuple(batch_getter(batch))
        else:
            getter = getattr(self.student, "modality_slices", None)
            if getter is None:
                return None
            slices = tuple(getter())
        valid = latent_loss_valid_mask(batch) if valid is None else valid
        validate_latent_loss_regions(valid, tuple(region for _, region in slices))
        return slices or None

    def _packed_document_regions(
        self,
        batch: Any,
        *,
        valid: torch.Tensor | None = None,
    ) -> tuple[tuple[int, str, slice], ...] | None:
        """Return real scalar-column regions only for a cross-sample pack.

        Explicitly check that document regions exclude invalid latent columns;
        capacity padding must not become another document or loss denominator.
        """
        num_documents = int(getattr(batch, "sequence_packing_num_documents", 1) or 1)
        if num_documents <= 1:
            return None
        getter = getattr(self.student, "document_modality_slices_for_batch", None)
        if not callable(getter):
            raise RuntimeError("A sequence-packed batch requires document-aware latent loss regions")
        regions = tuple(getter(batch))
        if {int(document_id) for document_id, _, _ in regions} != set(range(num_documents)):
            raise ValueError("Packed DMD loss regions do not cover every document exactly")
        valid = latent_loss_valid_mask(batch) if valid is None else valid
        validate_latent_loss_regions(valid, tuple(region for _, _, region in regions))
        return regions

    def _score_timestep_for_batch(self, device: torch.device, batch: Any) -> torch.Tensor:
        num_documents = int(getattr(batch, "sequence_packing_num_documents", 1) or 1)
        if num_documents <= 1:
            # Preserve test-double compatibility and the exact legacy RNG call.
            return self._sample_score_timestep(device)
        return self._sample_score_timestep(device, count=num_documents)

    def _modality_weight(self, name: str) -> float:
        raw = self.method_config.get("modality_loss_weights", None)
        value = raw.get(name, 1.0) if isinstance(raw, dict) else 1.0
        return 1.0 if value is None else float(value)

    def apply_configured_lrs(self) -> None:
        """Force student/critic LRs back to the configured values (post-resume)."""
        student_lr = float(self.training_config.optimizer.learning_rate)
        critic_lr = float(self.method_config.get("fake_score_learning_rate"))
        for optimizer, scheduler, lr in (
            (self._student_optimizer, self._student_lr_scheduler, student_lr),
            (self._critic_optimizer, self._critic_lr_scheduler, critic_lr),
        ):
            for group in optimizer.param_groups:
                group["lr"] = lr
                if "initial_lr" in group:
                    group["initial_lr"] = lr
            if hasattr(scheduler, "base_lrs"):
                scheduler.base_lrs = [lr] * len(scheduler.base_lrs)

    def _float_option(self, key: str, default: float) -> float:
        value = get_optional_float(self.method_config, key, where=f"method.{key}")
        return default if value is None else float(value)

    def _parse_score_timestep_warp_max(self) -> float:
        """Resolve the endpoint used by the continuous rational time warp."""
        warp_max = self._float_option("score_timestep_warp_max", 1.0)
        if not 0.0 < warp_max <= 1.0:
            raise ValueError(f"method.score_timestep_warp_max must satisfy 0 < max <= 1, got {warp_max}")
        max_ratio = self._score_max_timestep / float(self.student.num_train_timesteps)
        if max_ratio > warp_max:
            raise ValueError("method.max_timestep_ratio must not exceed method.score_timestep_warp_max, got "
                             f"{max_ratio} > {warp_max}")
        return warp_max

    def _parse_fake_score_guidance_scale(self) -> float:
        """Guidance on the critic's (fake) score inside the DMD gradient; 1 uses its conditional prediction alone."""
        scale = self._float_option("fake_score_guidance_scale", 1.0)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"method.fake_score_guidance_scale must be positive, got {scale}")
        if scale != 1.0 and self._cfg_uncond is None:
            raise ValueError("method.fake_score_guidance_scale != 1 requires method.cfg_uncond for the "
                             "critic's unconditional forward")
        return scale

    def _parse_fake_score_cfg_dropout_rate(self) -> float:
        """Probability that a critic flow-matching update trains the unconditional critic.

        A guided fake score needs a critic that has learned an unconditional prediction of the
        student distribution; dropout (default 0: never) supplies it with the same ``cfg_uncond``.
        """
        rate = self._float_option("fake_score_cfg_dropout_rate", 0.0)
        if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
            raise ValueError(f"method.fake_score_cfg_dropout_rate must be in [0, 1), got {rate}")
        if rate > 0.0 and self._cfg_uncond is None:
            raise ValueError("method.fake_score_cfg_dropout_rate > 0 requires method.cfg_uncond for the "
                             "critic's unconditional training forward")
        return rate

    def _critic_condition_dropped(self) -> bool:
        """Draw one critic condition-dropout decision, identical on every rank of an SP group.

        The draw comes from the method's SP-group-seeded generator, and SP rank 0's value is
        broadcast (as for the shared noise amount), so all ranks sharding one document agree.
        """
        generator = self.cuda_generator
        draw = torch.rand((1, ), generator=generator, device=generator.device, dtype=torch.float32)
        sp_group = getattr(self.student, "sp_group", None)
        if int(self.training_config.distributed.sp_size or 1) > 1 and sp_group is not None:
            sp_group.broadcast(draw, src=0)
        return bool(draw.item() < self._fake_score_cfg_dropout_rate)

    def _parse_fake_score_loss_space(self) -> dict[str, str]:
        """Resolve the critic regression space (``velocity`` or ``x0``), globally or per modality."""
        raw = self.method_config.get("fake_score_loss_space", None)
        if raw is None:
            return {"__default__": "velocity"}
        if isinstance(raw, str):
            mapping = {"__default__": raw}
        elif isinstance(raw, dict):
            mapping = {str(k).strip().lower(): str(v) for k, v in raw.items()}
            mapping.setdefault("__default__", "velocity")
        else:
            raise ValueError("method.fake_score_loss_space must be a string or a {modality: space} mapping, got "
                             f"{type(raw).__name__}")
        normalized: dict[str, str] = {}
        for key, value in mapping.items():
            space = str(value).strip().lower()
            if space not in ("velocity", "x0"):
                raise ValueError("method.fake_score_loss_space values must be one of {velocity, x0}, got "
                                 f"{value!r} for {key!r}")
            normalized[key] = space
        return normalized

    def _fake_score_space_for(self, modality_name: str) -> str:
        return self._fake_score_loss_space.get(modality_name, self._fake_score_loss_space["__default__"])

    def _sample_score_timestep(self, device: torch.device, *, count: int = 1) -> torch.Tensor:
        if count <= 0:
            raise ValueError("Score timestep sample count must be positive")
        shift = self._score_timestep_shift
        num_timesteps = float(self.student.num_train_timesteps)
        t_lo = self._score_min_timestep / num_timesteps
        t_hi = self._score_max_timestep / num_timesteps

        def uniform(low: float, high: float, dtype: torch.dtype) -> torch.Tensor:
            return torch.rand([count], device=device, dtype=dtype, generator=self.cuda_generator) * (high - low) + low

        if getattr(self, "_score_timestep_continuous", False):
            # FastGen draws the pre-warp coordinate continuously in float64,
            # then applies the rational shift. This method stores the inverse
            # shift because model adapters (H3: video 12, audio 3) apply their
            # own modality clocks afterwards. Bounds therefore belong to U,
            # not to the inverse-warped base time.
            u = uniform(t_lo, t_hi, torch.float64)
            inverse_shift = 1.0 / shift
            warp_max = getattr(self, "_score_timestep_warp_max", 1.0)
            t = u * inverse_shift * warp_max / (u * (inverse_shift - 1.0) + warp_max)
            return self.student.shift_and_clamp_timestep(t * num_timesteps).clamp(0.0, warp_max * num_timesteps)

        if shift == 1.0:
            # Draw inside the bounds directly; drawing over the full range
            # and clamping piles probability atoms onto both endpoints.
            timestep = torch.randint(self._score_min_timestep,
                                     self._score_max_timestep + 1, [count],
                                     device=device,
                                     dtype=torch.long,
                                     generator=self.cuda_generator)
        else:
            # Uniform in the warped coordinate, then inverted.
            sigma_lo = shift * t_lo / (1.0 + (shift - 1.0) * t_lo)
            sigma_hi = shift * t_hi / (1.0 + (shift - 1.0) * t_hi)
            u = uniform(sigma_lo, sigma_hi, torch.float32)
            timestep = (u / (shift - (shift - 1.0) * u) * num_timesteps).round().to(torch.long)
        return self.student.shift_and_clamp_timestep(timestep).clamp(self._score_min_timestep, self._score_max_timestep)

    def _loss_regions(
        self,
        batch: Any,
        valid: torch.Tensor | None,
        document_regions: tuple[tuple[int, str, slice], ...] | None,
    ) -> tuple[tuple[tuple[int | None, str, slice], ...], bool]:
        """Return ``(document_id, modality, region)`` rows and whether to log per-modality losses."""
        if document_regions is not None:
            return document_regions, True
        slices = self._modality_slices(batch, valid=valid)
        if slices is None:
            return ((None, "packed", slice(None)), ), False
        return tuple((None, name, region) for name, region in slices), True

    def _reduce_regions(
        self,
        batch: Any,
        regions: tuple[tuple[int | None, str, slice], ...],
        region_loss: Callable[[str, slice], torch.Tensor],
        *,
        device: torch.device,
        metric_prefix: str | None,
    ) -> tuple[torch.Tensor, dict[str, LogScalar]]:
        """Sum weighted modality losses, averaging over documents for a cross-sample pack."""
        packed = regions[0][0] is not None
        num_documents = int(batch.sequence_packing_num_documents) if packed else 1
        losses = [torch.zeros((), device=device, dtype=torch.float32) for _ in range(num_documents)]
        modality_losses: dict[str, list[torch.Tensor]] = {}
        for document_id, name, region in regions:
            loss_m = region_loss(name, region)
            losses[document_id or 0] = losses[document_id or 0] + self._modality_weight(name) * loss_m
            modality_losses.setdefault(name, []).append(loss_m.detach())
        metrics: dict[str, LogScalar] = {}
        if metric_prefix is not None:
            for name, values in modality_losses.items():
                # Without a cross-sample pack the raw values stay exact.
                metrics[f"{metric_prefix}{name}"] = torch.stack(values).mean() if packed else values[-1]
        return torch.stack(losses).mean() if packed else losses[0], metrics

    def _critic_flow_matching_loss(
        self,
        batch: Any,
        *,
        generator_pred_x0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any], dict[str, LogScalar]]:
        if generator_pred_x0 is None:
            with torch.no_grad():
                generator_pred_x0 = self._student_rollout(batch, with_grad=False)

        device = generator_pred_x0.device
        valid = latent_loss_valid_mask(batch)
        document_regions = self._packed_document_regions(batch, valid=valid)
        fake_score_timestep = self._score_timestep_for_batch(device, batch)
        noise = self._noise_like(generator_pred_x0)
        noisy_x0 = self._add_noise_for_batch(self.student, generator_pred_x0, noise, fake_score_timestep, batch)

        # Rate 0 draws nothing, so existing recipes keep their RNG stream.
        metrics: dict[str, LogScalar] = {}
        conditional = True
        if self._fake_score_cfg_dropout_rate > 0.0:
            conditional = not self._critic_condition_dropped()
            metrics["critic_cfg_dropout"] = 0.0 if conditional else 1.0

        regions, log_modalities = self._loss_regions(batch, valid, document_regions)
        # Match FastGen's fake_score_pred_type=x0 objective directly when every
        # modality uses it. Reweighting raw velocity MSE by sigma^2 is
        # algebraically equal before rounding, but estimating sigma from BF16
        # x_t introduces a low-noise bias (especially for H3 audio).
        all_x0 = all(self._fake_score_space_for(name) == "x0" for _, name, _ in regions)
        kind = "predict_x0" if all_x0 else "predict_noise"
        pred = getattr(self.critic, kind)(noisy_x0,
                                          fake_score_timestep,
                                          batch,
                                          conditional=conditional,
                                          cfg_uncond=self._cfg_uncond,
                                          attn_kind="dense")
        if not isinstance(pred, torch.Tensor):
            raise TypeError(f"DMD2 critic {kind} must return one packed tensor")
        target = generator_pred_x0 if all_x0 else noise - generator_pred_x0

        def region_loss(name: str, modality: slice) -> torch.Tensor:

            def region(tensor: torch.Tensor) -> torch.Tensor:
                return latent_loss_region(tensor, modality, valid).float()

            loss_m = torch.mean((region(pred) - region(target))**2)
            if not all_x0 and self._fake_score_space_for(name) == "x0":
                # For affine rectified flow, x0 MSE is sigma_m(t)^2 times
                # velocity MSE. Only mixed-space recipes, which need a single
                # forward for both spaces, use this conversion.
                with torch.no_grad():
                    num = torch.mean((region(noisy_x0) - region(generator_pred_x0))**2)
                    sigma_sq = num / torch.mean(region(target)**2)
                loss_m = sigma_sq * loss_m
            return loss_m

        loss, modality_metrics = self._reduce_regions(batch,
                                                      regions,
                                                      region_loss,
                                                      device=device,
                                                      metric_prefix="fake_score_loss_" if log_modalities else None)
        metrics.update(modality_metrics)
        batch.fake_score_latent_vis_dict = {
            "generator_pred_video": generator_pred_x0,
            "fake_score_timestep": fake_score_timestep,
        }
        outputs = {"fake_score_latent_vis_dict": batch.fake_score_latent_vis_dict}
        return loss, (batch.timesteps, batch.attn_metadata), outputs, metrics

    def _dmd_loss(
        self,
        generator_pred_x0: torch.Tensor,
        batch: Any,
    ) -> tuple[torch.Tensor, dict[str, LogScalar]]:
        guidance_scale = self._float_option("real_score_guidance_scale", 1.0)
        device = generator_pred_x0.device
        valid = latent_loss_valid_mask(batch)
        document_regions = self._packed_document_regions(batch, valid=valid)

        with torch.no_grad():
            timestep = self._score_timestep_for_batch(device, batch)
            noise = self._noise_like(generator_pred_x0)
            noisy_latents = self._add_noise_for_batch(self.student, generator_pred_x0, noise, timestep, batch)

            faker_x0 = self._score_predict_x0(self.critic, noisy_latents, timestep, batch, conditional=True)
            if self._fake_score_guidance_scale != 1.0:
                self._dmd_fake_uncond_forwards += 1
                faker_uncond_x0 = self._score_predict_x0(self.critic, noisy_latents, timestep, batch, conditional=False)
                faker_x0 = faker_uncond_x0 + (faker_x0 - faker_uncond_x0) * self._fake_score_guidance_scale
            real_cfg_x0 = self._score_predict_x0(self.teacher, noisy_latents, timestep, batch, conditional=True)
            # Scale 1 is the conditional prediction and needs no unconditional forward.
            if guidance_scale != 1.0:
                self._dmd_real_uncond_forwards += 1
                real_uncond_x0 = self._score_predict_x0(self.teacher, noisy_latents, timestep, batch, conditional=False)
                real_cfg_x0 = real_uncond_x0 + (real_cfg_x0 - real_uncond_x0) * guidance_scale

            # LatentVisCallback decodes these estimates on rank 0.
            batch.dmd_latent_vis_dict.update({
                "real_score_pred_video": real_cfg_x0.detach(),
                "faker_score_pred_video": faker_x0.detach(),
                "dmd_timestep": timestep.detach(),
            })

        regions, log_modalities = self._loss_regions(batch, valid, document_regions)

        def region_loss(_name: str, modality: slice) -> torch.Tensor:
            gen_m = latent_loss_region(generator_pred_x0, modality, valid).float()
            with torch.no_grad():
                # Keep the VSD weight stable for low-precision or degenerate
                # teacher residuals. Invalid scalars never enter this mean.
                real_m = latent_loss_region(real_cfg_x0, modality, valid).float()
                fake_m = latent_loss_region(faker_x0, modality, valid).float()
                denom = (gen_m - real_m).abs().mean() + 1e-6
                grad = torch.nan_to_num((fake_m - real_m) / denom)
            return 0.5 * F.mse_loss(gen_m, (gen_m - grad).detach())

        return self._reduce_regions(batch,
                                    regions,
                                    region_loss,
                                    device=device,
                                    metric_prefix="generator_loss_" if log_modalities else None)

    def _generator_update_interval(self) -> int:
        interval = get_optional_int(self.method_config,
                                    "generator_update_interval",
                                    where="method.generator_update_interval")
        if interval is None:
            interval = 5
        # Roles alternate exclusively: the student updates on every Nth
        # iteration and the critic on all others. DMD2's interval 1 (both roles
        # every step) would therefore never train the critic here.
        if interval < 2:
            raise ValueError("method.generator_update_interval must be at least 2: DMPDD updates only the critic "
                             f"between student updates, got {interval}")
        return interval

    def _should_update_student(self, iteration: int) -> bool:
        return iteration % self._generator_update_interval() == 0
