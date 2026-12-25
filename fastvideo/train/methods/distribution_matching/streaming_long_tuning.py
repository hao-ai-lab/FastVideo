# SPDX-License-Identifier: Apache-2.0
"""LongLive-style multi-stage self-forcing for streaming rollouts."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from fastvideo.logger import init_logger
from fastvideo.models.utils import pred_noise_to_pred_video
from fastvideo.train.methods.base import LogScalar
from fastvideo.train.methods.distribution_matching.self_forcing import SelfForcingMethod
from fastvideo.train.models.base import CausalModelBase
from fastvideo.train.utils.config import get_optional_float, get_optional_int

logger = init_logger(__name__)

_StepResult = tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]


@dataclass(frozen=True, slots=True)
class DistillStage:
    """Resolved multi-stage distillation stage."""

    name: str
    start_step: int
    end_step: int | None
    num_latent_t: int
    streaming_training: bool
    streaming_chunk_size: int | None = None
    streaming_max_length: int | None = None
    streaming_min_new_frame: int | None = None
    streaming_fixed_overlap_latents: int | None = None


@dataclass(slots=True)
class _StreamingState:
    stage: DistillStage
    batch: Any
    current_length: int = 0
    previous_latents: torch.Tensor | None = None
    cache_tag: str = "streaming_long"


@dataclass(frozen=True, slots=True)
class _StreamingChunkInfo:
    chunk_start: int
    chunk_end: int
    train_start: int
    train_end: int
    new_frames: int
    overlap: int
    current_length: int
    max_length: int


def _as_bool(raw: Any, *, where: str) -> bool:
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Expected bool at {where}, got {type(raw).__name__}")


def _as_int(raw: Any, *, where: str) -> int:
    value = get_optional_int({"raw": raw}, "raw", where=where)
    if value is None:
        raise ValueError(f"Expected int at {where}, got NoneType")
    return value


def parse_multi_phased_distill_schedule(raw: Any,
                                        *,
                                        default_num_latent_t: int,
                                        default_streaming_chunk_size: int | None = None,
                                        default_streaming_max_length: int | None = None) -> list[DistillStage]:
    """Parse a compact/list multi-stage schedule.

    Preferred YAML form: ``[{stage: self_forcing, end_step: 700, num_latent_t: 21}, ...]``. The compact string form
    ``"700:21,3000:240"`` treats the first stage as non-streaming self-forcing and later stages as streaming.
    """
    root = "multi_phased_distill_schedule"
    if raw is None or raw == "":
        max_length = int(default_streaming_max_length or default_num_latent_t)
        return [DistillStage("streaming_long", 0, None, max_length, True, default_streaming_chunk_size, max_length)]

    stages: list[DistillStage] = []
    previous_end = 0
    end_step: int | None
    if isinstance(raw, str):
        for idx, part in enumerate(p.strip() for p in raw.split(",") if p.strip()):
            fields = [field.strip() for field in part.split(":")]
            if len(fields) not in (2, 3):
                raise ValueError(f"{root} string entries must be 'end_step:num_latent_t' or "
                                 f"'start:end:num_latent_t', got {part!r}")
            start_step = previous_end if len(fields) == 2 else _as_int(fields[0], where=f"{root}.start_step")
            end_step = _as_int(fields[-2], where=f"{root}.end_step")
            num_latent_t = _as_int(fields[-1], where=f"{root}.num_latent_t")
            streaming = idx > 0
            stages.append(
                DistillStage("streaming_long" if streaming else "self_forcing", start_step, end_step, num_latent_t,
                             streaming, default_streaming_chunk_size if streaming else None,
                             num_latent_t if streaming else None))
            previous_end = end_step
    elif isinstance(raw, list | tuple):
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"{root} list entries must be dicts")
            where = f"{root}[{idx}]"
            name = str(item.get("stage", "") or item.get("name", "")).strip()
            streaming_raw = item.get("streaming_training")
            if streaming_raw is None:
                streaming = name in {"streaming_long", "long", "streaming"}
            else:
                streaming = _as_bool(streaming_raw, where=f"{where}.streaming_training")
            start_step = _as_int(item.get("start_step", previous_end), where=f"{where}.start_step")
            end_step = get_optional_int(item, "end_step", where=f"{where}.end_step")
            num_latent_t = _as_int(item.get(
                "num_latent_t", item.get("streaming_max_length", item.get("max_length", default_num_latent_t))),
                                   where=f"{where}.num_latent_t")
            optional = {
                key: get_optional_int(item, key, where=f"{where}.{key}")
                for key in ("streaming_chunk_size", "streaming_max_length", "streaming_min_new_frame",
                            "streaming_fixed_overlap_latents")
            }
            stages.append(
                DistillStage(name or ("streaming_long" if streaming else "self_forcing"), start_step, end_step,
                             num_latent_t, streaming, **optional))
            if end_step is not None:
                previous_end = end_step
    else:
        raise ValueError(f"{root} must be a list, string, or empty")
    if not stages:
        raise ValueError(f"{root} produced no stages")

    previous_end = 0
    for stage in stages:
        if stage.start_step < previous_end:
            raise ValueError("Distillation stages must be ordered and non-overlapping")
        if stage.end_step is not None and stage.end_step <= stage.start_step:
            raise ValueError("Distillation stage end_step must be > start_step")
        if stage.num_latent_t <= 0:
            raise ValueError("Distillation stage num_latent_t must be positive")
        if stage.streaming_training:
            chunk_size = stage.streaming_chunk_size or default_streaming_chunk_size
            overlap = stage.streaming_fixed_overlap_latents
            if (stage.streaming_max_length or stage.num_latent_t) <= 0:
                raise ValueError("streaming_max_length must be positive")
            if chunk_size is None or chunk_size <= 0:
                raise ValueError("streaming_chunk_size must be positive")
            if overlap is not None and overlap < 0:
                raise ValueError("streaming_fixed_overlap_latents must be non-negative")
            if overlap is not None and overlap >= chunk_size:
                raise ValueError("streaming_fixed_overlap_latents must be smaller than streaming_chunk_size")
        if stage.end_step is not None:
            previous_end = stage.end_step
    return stages


def select_distill_stage(stages: list[DistillStage], iteration: int) -> DistillStage:
    """Select the active stage for ``iteration``."""
    step = int(iteration)
    for stage in stages:
        if stage.start_step <= step and (stage.end_step is None or step < stage.end_step):
            return stage
    return stages[-1]


def _is_main_rank() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


class StreamingLongTuningMethod(SelfForcingMethod):
    """Two-stage MatrixGame/LongLive-style self-forcing method.

    Stage 1 uses the existing full self-forcing rollout over a short latent horizon. Stage 2 uses a persistent
    streaming sequence and trains on chunks generated with the causal student cache.
    """

    def __init__(self, *, cfg: Any, role_models: dict[str, Any]) -> None:
        vae_config = getattr(getattr(cfg.training, "pipeline_config", None), "vae_config", None)
        if vae_config is not None:
            vae_config.load_encoder = True
            vae_config.load_decoder = True
        super().__init__(cfg=cfg, role_models=role_models)
        if not isinstance(self.student, CausalModelBase):
            raise ValueError("StreamingLongTuningMethod requires a causal student")

        default_num_latent_t = int(self.training_config.data.num_latent_t)
        self._distill_stages = parse_multi_phased_distill_schedule(
            self.method_config.get("multi_phased_distill_schedule"),
            default_num_latent_t=default_num_latent_t,
            default_streaming_chunk_size=self._optional_int("streaming_chunk_size"),
            default_streaming_max_length=self._optional_int("streaming_max_length"))
        self._streaming_state: _StreamingState | None = None
        self._streaming_anchor_inject_k = int(self._optional_int("streaming_anchor_inject_k") or 1)
        if self._streaming_anchor_inject_k < 1:
            raise ValueError("method.streaming_anchor_inject_k must be >= 1")
        self._streaming_reencode_overlap_anchor = self._bool_option("streaming_reencode_overlap_anchor", True)
        self._streaming_require_full_blocks = self._bool_option("streaming_require_full_blocks", False)
        self._real_score_cfg = self._bool_option("real_score_cfg", True)
        self._score_min_timestep = self._score_timestep_from_ratio("min_timestep_ratio")
        self._score_max_timestep = self._score_timestep_from_ratio("max_timestep_ratio")

        max_stage_latents = max(s.num_latent_t for s in self._distill_stages)
        if max_stage_latents > default_num_latent_t:
            raise ValueError("training.data.num_latent_t must be at least the largest multi-stage horizon so prepared "
                             "conditioning is not trimmed before streaming: "
                             f"num_latent_t={default_num_latent_t}, max_stage_latents={max_stage_latents}")

    def _optional_int(self, key: str) -> int | None:
        return get_optional_int(self.method_config, key, where=f"method.{key}")

    def _bool_option(self, key: str, default: bool) -> bool:
        raw = self.method_config.get(key)
        return default if raw is None else _as_bool(raw, where=f"method.{key}")

    def single_train_step(self, batch: dict[str, Any], iteration: int) -> _StepResult:
        stage = select_distill_stage(self._distill_stages, iteration)
        if not stage.streaming_training:
            self._streaming_state = None
            return self._single_train_step_short(batch, iteration, stage)
        return self._single_train_step_streaming(batch, iteration, stage)

    def _prepare_stage_batch(self, raw_batch: dict[str, Any], num_latent_t: int) -> Any:
        raw_batch = self._with_padded_first_frame_latent(raw_batch,
                                                         target_latent_frames=int(
                                                             self.training_config.data.num_latent_t))
        training_batch = self.student.prepare_batch(raw_batch, generator=self.cuda_generator, latents_source="zeros")
        self._truncate_batch_latents(training_batch, num_latent_t)
        return training_batch

    def _single_train_step_short(self, batch: dict[str, Any], iteration: int, stage: DistillStage) -> _StepResult:
        training_batch = self._prepare_stage_batch(batch, stage.num_latent_t)
        update_student = self._should_update_student(iteration)
        latents = training_batch.latents
        generator_loss = torch.zeros((), device=latents.device, dtype=latents.dtype)
        if update_student:
            generator_loss = self._backward_student(self._student_rollout(training_batch, with_grad=True),
                                                    training_batch, None)
        with torch.no_grad():
            generator_pred_x0 = self._student_rollout(training_batch, with_grad=False)

        horizon = int(stage.num_latent_t)
        return self._finish_step(generator_pred_x0, training_batch, None, generator_loss, {},
                                 {"active_num_latent_t": float(horizon)}, iteration, stage, update_student,
                                 _StreamingChunkInfo(0, horizon - 1, 0, horizon - 1, horizon, 0, horizon, horizon))

    def _single_train_step_streaming(self, batch: dict[str, Any], iteration: int, stage: DistillStage) -> _StepResult:
        state = self._ensure_streaming_state(batch, stage)
        update_student = self._should_update_student(iteration)
        latents = state.batch.latents
        generator_loss = torch.zeros((), device=latents.device, dtype=latents.dtype)
        generator_outputs: dict[str, Any] = {}
        pred_x0, chunk_mask, chunk_info = self._generate_streaming_chunk(state, with_grad=update_student)
        if update_student:
            generator_loss = self._backward_student(pred_x0, state.batch, chunk_mask)
            generator_outputs["dmd_latent_vis_dict"] = {
                "generator_pred_video": pred_x0.detach(),
                "streaming_chunk_mask": chunk_mask.detach(),
            }
        metrics: dict[str, LogScalar] = {
            "streaming_current_length": float(state.current_length),
            "streaming_max_length": float(self._stage_max_length(stage)),
        }
        return self._finish_step(pred_x0.detach(), state.batch, chunk_mask, generator_loss, generator_outputs, metrics,
                                 iteration, stage, update_student, chunk_info)

    def _backward_student(self, pred_x0: torch.Tensor, batch: Any, chunk_mask: torch.Tensor | None) -> torch.Tensor:
        """Backpropagate the DMD loss at once (its context is taken before the score forwards); returns it detached."""
        student_ctx = (batch.timesteps, batch.attn_metadata_vsa)
        loss = self._dmd_loss_masked(pred_x0, batch, chunk_mask=chunk_mask)
        accum = getattr(getattr(self.training_config, "loop", None), "gradient_accumulation_steps", 1)
        self.student.backward(loss, student_ctx, grad_accum_rounds=max(1, int(accum or 1)))
        return loss.detach()

    def _finish_step(self, critic_x0: torch.Tensor, batch: Any, chunk_mask: torch.Tensor | None,
                     generator_loss: torch.Tensor, outputs: dict, stage_metrics: dict, iteration: int,
                     stage: DistillStage, update_student: bool, info: _StreamingChunkInfo) -> _StepResult:
        """Critic loss, logging and the step's return value; the student was already backpropagated."""
        fake_score_loss, critic_ctx, critic_outputs = self._critic_flow_matching_loss_for_x0(critic_x0,
                                                                                             batch,
                                                                                             chunk_mask=chunk_mask)
        if _is_main_rank():
            logger.info(
                "[StreamingLong] step=%s stage=%s chunk_latents=%s-%s "
                "train_latents=%s-%s new=%s overlap=%s current_length=%s/%s "
                "train=%s generator=%s critic=on", iteration, stage.name, info.chunk_start, info.chunk_end,
                info.train_start, info.train_end, info.new_frames, info.overlap, info.current_length, info.max_length,
                "generator+critic" if update_student else "critic", "on" if update_student else "off")
        loss_map = {
            "total_loss": generator_loss + fake_score_loss,
            "generator_loss": generator_loss,
            "fake_score_loss": fake_score_loss,
        }
        backward_ctx = {"update_student": False, "student_ctx": None, "critic_ctx": critic_ctx}
        metrics: dict[str, LogScalar] = {
            "update_student": float(update_student),
            "distill_stage_index": float(self._distill_stages.index(stage)),
            **stage_metrics,
        }
        return loss_map, {**outputs, **critic_outputs, "_fv_backward": backward_ctx}, metrics

    def _ensure_streaming_state(self, raw_batch: dict[str, Any], stage: DistillStage) -> _StreamingState:
        state = self._streaming_state
        if state is None or state.stage != stage or state.current_length >= self._stage_max_length(state.stage):
            if state is not None:
                self.student.clear_caches(cache_tag=state.cache_tag)
            training_batch = self._prepare_stage_batch(raw_batch, self._stage_max_length(stage))
            cache_tag = f"streaming_long_{id(training_batch)}"
            self.student.clear_caches(cache_tag=cache_tag)
            state = _StreamingState(stage=stage, batch=training_batch, cache_tag=cache_tag)
            self._streaming_state = state
        return state

    def _with_padded_first_frame_latent(self, raw_batch: dict[str, Any], *,
                                        target_latent_frames: int) -> dict[str, Any]:
        first = raw_batch.get("first_frame_latent")
        if first is None:
            return raw_batch
        if first.ndim != 5:
            raise ValueError(f"first_frame_latent must have shape [B, C, T, H, W], got {tuple(first.shape)}")
        pad_frames = int(target_latent_frames) - int(first.shape[2])
        if pad_frames <= 0:
            return raw_batch
        # Long tuning passes first-frame-only MatrixGame I2V condition as a full-length latent tensor.
        pad = torch.zeros(*first.shape[:2], pad_frames, *first.shape[3:], device=first.device, dtype=first.dtype)
        return {**raw_batch, "first_frame_latent": torch.cat([first, pad], dim=2)}

    def _generate_streaming_chunk(self, state: _StreamingState, *,
                                  with_grad: bool) -> tuple[torch.Tensor, torch.Tensor, _StreamingChunkInfo]:
        assert isinstance(self.student, CausalModelBase)
        batch = state.batch
        latents = batch.latents
        if latents is None:
            raise RuntimeError("TrainingBatch.latents is required")
        device, dtype, batch_size = latents.device, latents.dtype, int(latents.shape[0])
        max_length = self._stage_max_length(state.stage)
        chunk_size = self._stage_chunk_size(state.stage)
        current = int(state.current_length)
        remaining = max_length - current
        if remaining <= 0:
            raise RuntimeError("Streaming sequence has no remaining frames")

        if state.previous_latents is None:
            new_frames, overlap = min(chunk_size, remaining), 0
        else:
            new_frames = self._select_new_frame_count(state.stage, remaining=remaining, device=device)
            overlap = min(chunk_size - new_frames, int(state.previous_latents.shape[1]))
        if new_frames <= 0:
            raise RuntimeError("Streaming new frame count must be positive")
        if current + new_frames > max_length:
            raise RuntimeError("Streaming chunk would exceed max length")
        block_size = int(self._chunk_size)
        if block_size <= 0:
            raise ValueError("method.chunk_size must be positive")
        if self._streaming_require_full_blocks and new_frames % block_size != 0:
            raise ValueError("Streaming new-frame count must be divisible by method.chunk_size: "
                             f"new_frames={new_frames}, chunk_size={block_size}")

        denoising_steps = self._get_denoising_step_list(device)
        noise_full = self._randn((batch_size, new_frames, *latents.shape[2:]), device, dtype)
        block_lengths = [min(block_size, new_frames - start) for start in range(0, new_frames, block_size)]
        exit_indices = self._sample_exit_indices(num_blocks=len(block_lengths),
                                                 num_steps=int(denoising_steps.numel()),
                                                 device=device)
        timestep_bounds = self._get_self_forcing_timestep_bounds(denoising_steps, int(exit_indices[0]))
        enable_grad = bool(with_grad) and bool(self._enable_gradient_in_rollout) and torch.is_grad_enabled()
        blocks: list[torch.Tensor] = []
        local_start = 0
        for exit_idx, block_frames in zip(exit_indices, block_lengths, strict=True):
            noisy_block = noise_full[:, local_start:local_start + block_frames]
            blocks.append(
                self._rollout_streaming_block(noisy_block, state, denoising_steps, int(exit_idx), current + local_start,
                                              enable_grad))
            local_start += block_frames
        pred_x0_chunk = torch.cat(blocks, dim=1)
        batch.denoised_timestep_from, batch.denoised_timestep_to = timestep_bounds

        if overlap > 0 and state.previous_latents is not None:
            previous = state.previous_latents.detach()
            if self._streaming_reencode_overlap_anchor:
                full_chunk = self._process_first_frame_anchor(torch.cat([previous, pred_x0_chunk], dim=1),
                                                              target_latents=chunk_size)
            else:
                full_chunk = torch.cat([previous[:, -overlap:], pred_x0_chunk], dim=1)
            chunk_mask = torch.zeros((batch_size, chunk_size, 1, 1, 1), device=device, dtype=torch.bool)
            chunk_mask[:, overlap:] = True
        else:
            full_chunk = pred_x0_chunk
            chunk_mask = torch.ones((batch_size, new_frames, 1, 1, 1), device=device, dtype=torch.bool)

        end = current + new_frames
        state.current_length = end
        arch_config = self.training_config.pipeline_config.vae_config.arch_config  # type: ignore[union-attr]
        frame_start = max(0, current - overlap)
        frame_end = frame_start + int(full_chunk.shape[1])
        batch.matrixgame_streaming_chunk_info = {
            "frame_start": frame_start,
            "frame_end": frame_end,
            "new_frame_start": overlap,
            "new_frames": new_frames,
            "gradient_mask": chunk_mask,
            "condition_image_latents": None,
            "condition_image_embeds": None,
            "generator_chunk_start": current,
            "generator_chunk_end": end,
            "generator_action_frame_end": (end - 1) * int(arch_config.temporal_compression_ratio) + 1,
            "window_label": f"window_{frame_start}_{frame_end}",
        }
        state.previous_latents = full_chunk.detach()[:, -chunk_size:]
        if _is_main_rank():
            logger.info("[StreamingLong] stage=%s start=%s new=%s overlap=%s "
                        "blocks=%s current_length=%s/%s", state.stage.name, current, new_frames, overlap, block_lengths,
                        end, max_length)
        return full_chunk, chunk_mask, _StreamingChunkInfo(current - overlap, end - 1, current, end - 1, new_frames,
                                                           overlap, end, max_length)

    def _randn(self, shape: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype, generator=self.cuda_generator)

    def _rollout_streaming_block(self, noisy_block: torch.Tensor, state: _StreamingState, denoising_steps: torch.Tensor,
                                 exit_idx: int, start_frame: int, enable_grad: bool) -> torch.Tensor:
        """Denoise one block to its exit step, then store its re-noised prediction in the KV cache."""
        ones = torch.ones(noisy_block.shape[:2], device=noisy_block.device, dtype=torch.float32)

        def predict(noisy: torch.Tensor, timestep: torch.Tensor, store_kv: bool) -> torch.Tensor | None:
            return self.student.predict_noise_streaming(noisy,
                                                        timestep,
                                                        state.batch,
                                                        conditional=True,
                                                        cache_tag=state.cache_tag,
                                                        store_kv=store_kv,
                                                        cur_start_frame=start_frame,
                                                        cfg_uncond=self._cfg_uncond,
                                                        attn_kind="vsa")

        pred_x0: torch.Tensor | None = None
        for step_idx, current_timestep in enumerate(denoising_steps):
            timestep = current_timestep * ones
            with torch.set_grad_enabled(enable_grad and step_idx == exit_idx):
                pred_noise = predict(noisy_block, timestep, False)
                if pred_noise is None:
                    raise RuntimeError("predict_noise_streaming returned None")
                pred_x0 = pred_noise_to_pred_video(pred_noise=pred_noise.flatten(0, 1),
                                                   noise_input_latent=noisy_block.flatten(0, 1),
                                                   timestep=timestep,
                                                   scheduler=self._sf_scheduler).unflatten(0, pred_noise.shape[:2])
            if step_idx == exit_idx or step_idx + 1 >= int(denoising_steps.numel()):
                break
            next_timestep = denoising_steps[step_idx + 1] * ones
            if self._student_sample_type == "sde":
                noise = self._randn(pred_x0.shape, pred_x0.device, pred_x0.dtype)
                noisy_block = self._sf_add_noise(pred_x0, noise, next_timestep)
            else:
                sigma_cur = self._timestep_to_sigma(timestep).view(*ones.shape, 1, 1, 1)
                sigma_next = self._timestep_to_sigma(next_timestep).view(*ones.shape, 1, 1, 1)
                eps = (noisy_block - (1 - sigma_cur) * pred_x0) / sigma_cur.clamp_min(1e-8)
                noisy_block = (1 - sigma_next) * pred_x0 + sigma_next * eps
        if pred_x0 is None:
            raise RuntimeError("Streaming rollout produced no block")

        with torch.no_grad():
            context_timestep = ones * float(self._context_noise)
            noise = self._randn(pred_x0.shape, pred_x0.device, pred_x0.dtype)
            predict(self._sf_add_noise(pred_x0.detach(), noise, context_timestep), context_timestep, True)
        return pred_x0

    def _get_self_forcing_timestep_bounds(self, step_list: torch.Tensor, exit_idx: int) -> tuple[int, int]:
        schedule = self._sf_scheduler.timesteps.to(device=step_list.device, dtype=torch.float32)

        def bound(idx: int) -> int:
            nearest = torch.argmin((schedule - step_list[idx].to(dtype=schedule.dtype)).abs(), dim=0)
            return int(self.student.num_train_timesteps) - int(nearest.item())

        last = int(step_list.numel()) - 1
        exit_idx = min(int(exit_idx), last)
        return bound(exit_idx), 0 if exit_idx == last else bound(exit_idx + 1)

    def _process_first_frame_anchor(self, frames: torch.Tensor, *, target_latents: int) -> torch.Tensor:
        if frames.shape[1] <= 1:
            return frames
        process_latents = min(int(target_latents), int(frames.shape[1]))
        if process_latents <= 1:
            return frames[:, -process_latents:]
        vae = getattr(self.student, "vae", None)
        if vae is None:
            raise RuntimeError("Streaming first-frame anchor requires student.vae")
        self._require_vae_encoder(vae)

        inject_k = min(int(self._streaming_anchor_inject_k), process_latents)
        window = frames[:, -process_latents:]
        with torch.no_grad():
            if inject_k == 1:
                # Decode the whole history up to the anchor and re-encode only its last pixel frame as an image.
                history = frames[:, :-(process_latents - 1)]
                pixels = vae.decode(self._denormalize_wan_latents(history, vae=vae))[:, :, -1:]
            else:
                pixels = vae.decode(self._denormalize_wan_latents(window[:, :inject_k], vae=vae))
            anchor = self._encode_wan_latent(vae, pixels.float(), like=frames)
        return torch.cat([anchor, window[:, inject_k:]], dim=1)

    def _wan_mean_std(self, vae: Any, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        cfg = getattr(vae, "config", None)
        if cfg is None or not hasattr(cfg, "latents_mean") or not hasattr(cfg, "latents_std"):
            return None
        mean, std = (torch.tensor(v, device=like.device, dtype=like.dtype).view(1, -1, 1, 1, 1)
                     for v in (cfg.latents_mean, cfg.latents_std))
        return mean, std

    def _denormalize_wan_latents(self, frames: torch.Tensor, *, vae: Any) -> torch.Tensor:
        latents = frames.permute(0, 2, 1, 3, 4).float()
        stats = self._wan_mean_std(vae, latents)
        if stats is not None:
            return latents * stats[1] + stats[0]
        if hasattr(vae, "scaling_factor"):
            latents = latents / self._vae_tensor_attr(vae, "scaling_factor", like=latents, default=1.0)
        return latents + self._vae_tensor_attr(vae, "shift_factor", like=latents, default=0.0)

    def _normalize_wan_latents(self, latents: torch.Tensor, *, vae: Any) -> torch.Tensor:
        stats = self._wan_mean_std(vae, latents)
        if stats is not None:
            return (latents - stats[0]) / stats[1]
        latents = latents - self._vae_tensor_attr(vae, "shift_factor", like=latents, default=0.0)
        if hasattr(vae, "scaling_factor"):
            latents = latents * self._vae_tensor_attr(vae, "scaling_factor", like=latents, default=1.0)
        return latents

    def _encode_wan_latent(self, vae: Any, pixels: torch.Tensor, *, like: torch.Tensor) -> torch.Tensor:
        encoded = vae.encode(pixels)
        latent_dist = getattr(encoded, "latent_dist", None)
        if isinstance(encoded, torch.Tensor):
            raw_latent = encoded
        elif hasattr(encoded, "mode"):
            raw_latent = encoded.mode()
        elif latent_dist is not None:
            raw_latent = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.mean
        else:
            raw_latent = getattr(encoded, "mean", None)
            if not isinstance(raw_latent, torch.Tensor):
                raise RuntimeError("Unsupported VAE encode output")
        raw_latent = raw_latent.to(device=like.device, dtype=torch.float32)
        return self._normalize_wan_latents(raw_latent, vae=vae).permute(0, 2, 1, 3, 4).to(dtype=like.dtype)

    def _require_vae_encoder(self, vae: Any) -> None:
        target = getattr(vae, "module", vae)
        if getattr(target, "encoder", None) is None:
            raise RuntimeError("Streaming first-frame anchor requires a VAE loaded with encoder weights")

        def missing_cache() -> bool:
            return getattr(target, "use_feature_cache", False) and not hasattr(target, "_enc_feat_map")

        if missing_cache():
            config = getattr(target, "config", None)
            if config is not None:
                config.load_encoder = True
            clear_cache = getattr(target, "clear_cache", None)
            if callable(clear_cache):
                clear_cache()
        if missing_cache():
            raise RuntimeError("Streaming first-frame anchor requires VAE encoder feature-cache buffers")

    def _vae_tensor_attr(self, vae: Any, name: str, *, like: torch.Tensor, default: float) -> torch.Tensor:
        value = getattr(vae, name, None)
        if value is None and hasattr(vae, "module"):
            value = getattr(vae.module, name, None)
        return torch.as_tensor(default if value is None else value, device=like.device, dtype=like.dtype)

    def _select_new_frame_count(self, stage: DistillStage, *, remaining: int, device: torch.device) -> int:
        chunk_size = self._stage_chunk_size(stage)
        fixed_overlap = stage.streaming_fixed_overlap_latents
        if fixed_overlap is None:
            fixed_overlap = self._optional_int("streaming_fixed_overlap_latents")
        if fixed_overlap is not None:
            return min(chunk_size - fixed_overlap, remaining)

        min_new = stage.streaming_min_new_frame
        if min_new is None:
            min_new = self._optional_int("streaming_min_new_frame")
        min_new = max(1, chunk_size if min_new is None else min_new)
        max_new = min(chunk_size, remaining)
        if max_new <= min_new:
            return max_new
        # Match LongLive's step-by-num_frame_per_block selection. With the
        # official 21/18 setting this chooses 18 until the final short chunk.
        choices = range(min_new, max_new, int(self._chunk_size))
        if _is_main_rank():
            idx = torch.randint(low=0,
                                high=len(choices),
                                size=(1, ),
                                device=device,
                                dtype=torch.long,
                                generator=self.cuda_generator)
        else:
            idx = torch.empty((1, ), device=device, dtype=torch.long)
        if dist.is_initialized():
            dist.broadcast(idx, src=0)
        return choices[int(idx.item())]

    def _stage_max_length(self, stage: DistillStage) -> int:
        return int(stage.streaming_max_length or stage.num_latent_t)

    def _stage_chunk_size(self, stage: DistillStage) -> int:
        chunk_size = stage.streaming_chunk_size
        if chunk_size is None:
            chunk_size = self._optional_int("streaming_chunk_size")
        chunk_size = int(self._chunk_size if chunk_size is None else chunk_size)
        if chunk_size <= 0:
            raise ValueError("streaming_chunk_size must be positive")
        return chunk_size

    def _truncate_batch_latents(self, batch: Any, num_latent_t: int) -> None:
        num_latent_t = int(num_latent_t)
        for name in ("latents", "noise_latents", "noisy_model_input", "noise"):
            value = getattr(batch, name)
            if value is not None:
                setattr(batch, name, value[:, :num_latent_t])
        if batch.latents is not None:
            b, t, c, h, w = (int(n) for n in batch.latents.shape)
            batch.raw_latent_shape = (b, c, t, h, w)
        if batch.timesteps is not None and batch.timesteps.ndim == 2:
            batch.timesteps = batch.timesteps[:, :num_latent_t]
        if batch.sigmas is not None and batch.sigmas.ndim >= 1:
            batch.sigmas = batch.sigmas[:num_latent_t] if batch.sigmas.ndim == 1 else batch.sigmas[:, :num_latent_t]

        build_metadata = getattr(self.student, "_build_attention_metadata", None)
        if callable(build_metadata):
            batch.attn_metadata = batch.attn_metadata_vsa = None
            build_metadata(batch)
            batch.attn_metadata_vsa = copy.copy(batch.attn_metadata)
            if batch.attn_metadata is not None:
                batch.attn_metadata.VSA_sparsity = 0.0

    def _noised_for_score(self, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(timestep, noise, noisy x0)``; the timestep is drawn before the noise."""
        timestep = self._sample_score_timestep(int(x0.shape[0]), device=x0.device)
        noise = self._randn(x0.shape, x0.device, x0.dtype)
        return timestep, noise, self._sf_add_noise(x0, noise, timestep)

    def _critic_flow_matching_loss_for_x0(self, generator_pred_x0: torch.Tensor, batch: Any, *,
                                          chunk_mask: torch.Tensor | None) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        timestep, noise, noisy_x0 = self._noised_for_score(generator_pred_x0)
        pred_noise = self.critic.predict_noise(noisy_x0,
                                               timestep,
                                               batch,
                                               conditional=True,
                                               cfg_uncond=self._cfg_uncond,
                                               attn_kind="dense")
        loss = self._masked_mean((pred_noise - (noise - generator_pred_x0))**2, chunk_mask)
        batch.fake_score_latent_vis_dict = {
            "generator_pred_video": generator_pred_x0,
            "fake_score_timestep": timestep,
        }
        return loss, (batch.timesteps, batch.attn_metadata), {
            "fake_score_latent_vis_dict": batch.fake_score_latent_vis_dict
        }

    def _dmd_loss_masked(self, generator_pred_x0: torch.Tensor, batch: Any, *,
                         chunk_mask: torch.Tensor | None) -> torch.Tensor:
        guidance_scale = get_optional_float(self.method_config,
                                            "real_score_guidance_scale",
                                            where="method.real_score_guidance_scale")
        if guidance_scale is None:
            guidance_scale = 1.0
        with torch.no_grad():
            timestep, _, noisy = self._noised_for_score(generator_pred_x0)

            def predict_x0(model: Any, conditional: bool) -> torch.Tensor:
                return self._predict_x0_with_scheduler(model,
                                                       noisy,
                                                       timestep,
                                                       batch,
                                                       conditional=conditional,
                                                       attn_kind="dense")

            fake_x0 = predict_x0(self.critic, True)
            real_x0 = predict_x0(self.teacher, True)
            if self._real_score_cfg:
                uncond_x0 = predict_x0(self.teacher, False)
                real_x0 = uncond_x0 + (real_x0 - uncond_x0) * guidance_scale
            denom = torch.abs(generator_pred_x0.float() - real_x0.float()).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = torch.nan_to_num((fake_x0 - real_x0) / denom.clamp_min(1e-6))
        x0 = generator_pred_x0.float()
        return self._masked_mean(0.5 * (x0 - (x0 - grad.float()).detach())**2, chunk_mask)

    def _score_timestep_from_ratio(self, key: str) -> int | None:
        ratio = get_optional_float(self.method_config, key, where=f"method.{key}")
        if ratio is None:
            return None
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"method.{key} must be in [0, 1], got {ratio}")
        return int(round(ratio * int(self.student.num_train_timesteps)))

    def _sample_score_timestep(self, batch_size: int, *, device: torch.device) -> torch.Tensor:
        num_train = int(self.student.num_train_timesteps)
        timestep = torch.randint(0,
                                 num_train, [batch_size],
                                 device=device,
                                 dtype=torch.long,
                                 generator=self.cuda_generator)
        timestep = self.student.shift_and_clamp_timestep(timestep)
        low, high = self._score_min_timestep, self._score_max_timestep
        if low is not None or high is not None:
            timestep = timestep.clamp(min=low or 0, max=num_train if high is None else high)
        return timestep

    def _masked_mean(self, values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return values.mean()
        mask_f = mask.to(device=values.device, dtype=values.dtype)
        while mask_f.ndim < values.ndim:
            mask_f = mask_f.unsqueeze(-1)
        return (values * mask_f).sum() / mask_f.expand_as(values).sum().clamp_min(1.0)
