# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch  # type: ignore

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.utils import pred_noise_to_pred_video, pred_noise_to_x_bound
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult

try:
    from fastvideo.attention.backends.video_sparse_attn import (VideoSparseAttentionBackend)
    vsa_available = True
except ImportError:
    vsa_available = False
    VideoSparseAttentionBackend = None  # type: ignore

logger = init_logger(__name__)

VAE_TIME_COMPRESSION_RATIO = 4


def _make_kv_cache(num_blocks: int, shape: list[int], dtype: torch.dtype, device: torch.device) -> list[dict[str, Any]]:
    """One zeroed key/value entry per transformer block."""
    return [{name: torch.zeros(shape, dtype=dtype, device=device) for name in ("k", "v")} for _ in range(num_blocks)]


def _make_self_attn_cache(num_blocks: int, shape: list[int], dtype: torch.dtype, device: torch.device) -> list[dict]:
    kv_cache = _make_kv_cache(num_blocks, shape, dtype, device)
    for entry in kv_cache:
        entry["global_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
        entry["local_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
    return kv_cache


@dataclass
class BlockProcessingContext:
    batch: ForwardBatch
    block_idx: int
    start_index: int
    kv_cache1: list[dict[Any, Any]]
    kv_cache2: list[dict[Any, Any]] | None
    kv_cache_mouse: list[dict[Any, Any]] | None
    kv_cache_keyboard: list[dict[Any, Any]] | None
    crossattn_cache: list[dict[Any, Any]]
    timesteps: torch.Tensor
    block_sizes: list[int]
    noise_pool: list[torch.Tensor] | None
    fastvideo_args: FastVideoArgs
    target_dtype: torch.dtype
    autocast_enabled: bool
    boundary_timestep: float | None
    high_noise_timesteps: torch.Tensor | None
    context_noise: float
    image_kwargs: dict[str, Any]
    pos_cond_kwargs: dict[str, Any]

    def get_kv_cache(self, timestep_val: float) -> list[dict[Any, Any]]:
        if self.boundary_timestep is None or timestep_val >= self.boundary_timestep:
            return self.kv_cache1
        assert self.kv_cache2 is not None, "kv_cache2 is not initialized"
        return self.kv_cache2


class MatrixGame2CausalDenoisingStage(DenoisingStage):

    def __init__(self, transformer, scheduler, pipeline=None, transformer_2=None, vae=None) -> None:
        super().__init__(transformer, scheduler, pipeline, transformer_2, vae)
        self.transformer = transformer
        self.transformer_2 = transformer_2
        self.vae = vae
        self.num_transformer_blocks = len(self.transformer.blocks)

        self.num_frame_per_block = getattr(self.transformer, 'num_frame_per_block', 1)
        self.sliding_window_num_frames = 15
        arch_config = getattr(getattr(self.transformer, 'config', None), 'arch_config', None)
        if arch_config is not None:
            self.num_frame_per_block = getattr(arch_config, 'num_frames_per_block', self.num_frame_per_block)
            self.sliding_window_num_frames = getattr(arch_config, 'sliding_window_num_frames', 15)

        try:
            self.local_attn_size = getattr(self.transformer, "local_attn_size", -1)
        except Exception:
            self.local_attn_size = -1

        assert self.local_attn_size != -1, (f"local_attn_size must be set for Matrix-Game causal inference, "
                                            f"got {self.local_attn_size}. Check MatrixGame2WanVideoArchConfig.")
        assert self.num_frame_per_block > 0, (f"num_frame_per_block must be positive, got {self.num_frame_per_block}")

        logger.info("Matrix-Game 2.0 causal inference initialized: "
                    "local_attn_size=%s, num_frame_per_block=%s", self.local_attn_size, self.num_frame_per_block)

        self.action_config = getattr(self.transformer, 'action_config', {})
        self.use_action_module = len(self.action_config) > 0

        self._streaming_initialized: bool = False
        self._streaming_ctx: BlockProcessingContext | None = None

    def _build_context(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> BlockProcessingContext:
        """Resolve the timesteps, blocks and conditioning of one generation and allocate its caches."""
        latents = batch.latents
        batch_size, _, num_frames, height, width = latents.shape
        pipeline_config = fastvideo_args.pipeline_config
        target_dtype = torch.bfloat16

        patch_size = self.transformer.patch_size
        self.frame_seq_length = height * width // (patch_size[-1] * patch_size[-2])

        timesteps = torch.tensor(pipeline_config.dmd_denoising_steps, dtype=torch.long).cpu()
        if pipeline_config.warp_denoising_step:
            scheduler_timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            timesteps = scheduler_timesteps[1000 - timesteps]
        timesteps = timesteps.to(get_local_torch_device())

        boundary_timestep = high_noise_timesteps = None
        boundary_ratio = getattr(pipeline_config.dit_config, 'boundary_ratio', None)
        if boundary_ratio is not None:
            boundary_timestep = boundary_ratio * self.scheduler.num_train_timesteps
            high_noise_timesteps = timesteps[timesteps >= boundary_timestep]

        image_embeds = batch.image_embeds
        if len(image_embeds) > 0:
            assert torch.isnan(image_embeds[0]).sum() == 0
            image_embeds = [image_embed.to(target_dtype) for image_embed in image_embeds]
        assert torch.isnan(batch.prompt_embeds[0]).sum() == 0

        cache_kwargs: dict[str, Any] = {"batch_size": batch_size, "dtype": target_dtype, "device": latents.device}
        kv_cache1 = self._initialize_kv_cache(**cache_kwargs)
        kv_cache2 = self._initialize_kv_cache(**cache_kwargs) if boundary_timestep is not None else None
        kv_cache_mouse = kv_cache_keyboard = None
        if self.use_action_module:
            kv_cache_mouse, kv_cache_keyboard = self._initialize_action_kv_cache(**cache_kwargs)
        crossattn_cache = self._initialize_crossattn_cache(max_text_len=257, **cache_kwargs)  # 1 CLS + 256 patch tokens

        if num_frames % self.num_frame_per_block != 0:
            raise ValueError("num_frames must be divisible by num_frame_per_block for causal denoising")
        block_sizes = [self.num_frame_per_block] * (num_frames // self.num_frame_per_block)
        if boundary_timestep is not None:
            block_sizes[0] = 1

        # NOTE: Matrix-Game 2.0 does NOT process the first frame separately.
        # The first frame information is already encoded in batch.image_latent (cond_concat)
        # and will be used by the model via channel concatenation: torch.cat([x, cond_concat], dim=1)

        return BlockProcessingContext(
            batch=batch,
            block_idx=0,
            start_index=0,
            kv_cache1=kv_cache1,
            kv_cache2=kv_cache2,
            kv_cache_mouse=kv_cache_mouse,
            kv_cache_keyboard=kv_cache_keyboard,
            crossattn_cache=crossattn_cache,
            timesteps=timesteps,
            block_sizes=block_sizes,
            noise_pool=None,
            fastvideo_args=fastvideo_args,
            target_dtype=target_dtype,
            autocast_enabled=not fastvideo_args.disable_autocast,
            boundary_timestep=boundary_timestep,
            high_noise_timesteps=high_noise_timesteps,
            context_noise=getattr(pipeline_config, "context_noise", 0),
            image_kwargs={"encoder_hidden_states_image": image_embeds},
            pos_cond_kwargs={},
        )

    def _denoise_block(self, ctx: BlockProcessingContext, **process_kwargs) -> None:
        """Denoise the context's current block in place, then advance the context to the next block."""
        latents = ctx.batch.latents
        current_num_frames = ctx.block_sizes[ctx.block_idx]
        block = slice(ctx.start_index, ctx.start_index + current_num_frames)
        block_kwargs: dict[str, Any] = {
            "batch": ctx.batch,
            "start_index": ctx.start_index,
            "current_num_frames": current_num_frames,
            "ctx": ctx,
            "action_kwargs": self._prepare_action_kwargs(ctx.batch, ctx.start_index, current_num_frames),
        }
        current_latents = self._process_single_block(current_latents=latents[:, :, block],
                                                     timesteps=ctx.timesteps,
                                                     **block_kwargs,
                                                     **process_kwargs)
        latents[:, :, block] = current_latents

        # Update KV caches with clean context
        self._update_context_cache(current_latents=current_latents, context_noise=ctx.context_noise, **block_kwargs)

        ctx.start_index += current_num_frames
        ctx.block_idx += 1

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        ctx = self._build_context(batch, fastvideo_args)
        with self.progress_bar(total=len(ctx.block_sizes) * len(ctx.timesteps)) as progress_bar:
            for _ in ctx.block_sizes:
                self._denoise_block(ctx, progress_bar=progress_bar)

        if ctx.boundary_timestep is not None:
            num_frames_to_remove = self.num_frame_per_block - 1
            if num_frames_to_remove > 0:
                batch.latents = batch.latents[:, :, :-num_frames_to_remove, :, :]
        return batch

    def _prepare_action_kwargs(self, batch: ForwardBatch, start_index: int, num_frames: int) -> dict[str, Any]:
        if not self.use_action_module:
            return {}

        end_frame_idx = 1 + VAE_TIME_COMPRESSION_RATIO * (start_index + num_frames - 1)
        # CRITICAL: Pass num_frame_per_block to model - this should be num_frames (current block size)
        action_kwargs: dict[str, Any] = {'num_frame_per_block': num_frames}
        for name in ('mouse_cond', 'keyboard_cond'):
            cond = getattr(batch, name, None)
            if cond is not None:
                action_kwargs[name] = cond[:, :end_frame_idx]
        return action_kwargs

    def _head_dims(self) -> list[int]:
        num_attention_heads = self.transformer.num_attention_heads
        return [
            num_attention_heads,
            getattr(self.transformer, 'attention_head_dim', self.transformer.hidden_size // num_attention_heads)
        ]

    def _initialize_kv_cache(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> list[dict]:
        num_frames = self.local_attn_size if self.local_attn_size != -1 else self.sliding_window_num_frames
        shape = [batch_size, num_frames * self.frame_seq_length, *self._head_dims()]
        return _make_self_attn_cache(self.num_transformer_blocks, shape, dtype, device)

    def _initialize_action_kv_cache(self, batch_size: int, dtype: torch.dtype, device: torch.device):
        action_heads = self.action_config.get('heads_num', 16)
        mouse_head_dim = self.action_config.get('mouse_hidden_dim', 1024) // action_heads
        keyboard_head_dim = self.action_config.get('keyboard_hidden_dim', 1024) // action_heads
        kv_cache_size = self.local_attn_size if self.local_attn_size != -1 else 15

        mouse_shape = [batch_size * self.frame_seq_length, kv_cache_size, action_heads, mouse_head_dim]
        keyboard_shape = [batch_size, kv_cache_size, action_heads, keyboard_head_dim]
        kv_cache_mouse = _make_self_attn_cache(self.num_transformer_blocks, mouse_shape, dtype, device)
        kv_cache_keyboard = _make_self_attn_cache(self.num_transformer_blocks, keyboard_shape, dtype, device)
        return kv_cache_mouse, kv_cache_keyboard

    def _initialize_crossattn_cache(self, batch_size: int, max_text_len: int, dtype: torch.dtype,
                                    device: torch.device) -> list[dict]:
        shape = [batch_size, max_text_len, *self._head_dims()]
        crossattn_cache = _make_kv_cache(self.num_transformer_blocks, shape, dtype, device)
        for entry in crossattn_cache:
            entry["is_init"] = False
        return crossattn_cache

    def _build_attn_metadata(self, step_idx: int, raw_latent_shape: tuple[int, int, int],
                             fastvideo_args: FastVideoArgs) -> Any:
        """VSA metadata, or None when another attention backend is in use."""
        if not vsa_available or self.attn_backend != VideoSparseAttentionBackend:
            return None
        self.attn_metadata_builder_cls = self.attn_backend.get_builder_cls()
        if self.attn_metadata_builder_cls is None:
            return None
        self.attn_metadata_builder = self.attn_metadata_builder_cls()
        attn_metadata = self.attn_metadata_builder.build(
            current_timestep=step_idx,
            raw_latent_shape=raw_latent_shape,
            patch_size=fastvideo_args.pipeline_config.dit_config.patch_size,
            VSA_sparsity=fastvideo_args.VSA_sparsity,
            device=get_local_torch_device(),
        )
        assert attn_metadata is not None, "attn_metadata cannot be None"
        return attn_metadata

    def _process_single_block(
        self,
        current_latents: torch.Tensor,
        batch: ForwardBatch,
        start_index: int,
        current_num_frames: int,
        timesteps: torch.Tensor,
        ctx: BlockProcessingContext,
        action_kwargs: dict[str, Any],
        noise_generator: Callable[[tuple, torch.dtype, int], torch.Tensor]
        | None = None,
        progress_bar: Any | None = None,
    ) -> torch.Tensor:
        noise_latents_btchw = current_latents.permute(0, 2, 1, 3, 4)
        independent_first_frame = getattr(self.transformer, 'independent_first_frame', False)
        last_high_noise_step = -1
        if ctx.boundary_timestep is not None and ctx.high_noise_timesteps is not None:
            last_high_noise_step = len(ctx.high_noise_timesteps) - 1

        for i, t_cur in enumerate(timesteps):
            if getattr(self, "interrupt", False):
                break
            low_noise = ctx.boundary_timestep is not None and t_cur < ctx.boundary_timestep
            current_model = self.transformer_2 if low_noise and self.transformer_2 is not None else self.transformer

            noise_latents = noise_latents_btchw.clone()
            latent_model_input = current_latents.to(ctx.target_dtype)

            if batch.image_latent is not None and independent_first_frame and start_index == 0:
                latent_model_input = torch.cat([latent_model_input, batch.image_latent.to(ctx.target_dtype)], dim=2)

            # t_expand needs to be [batch * frames] to match flattened pred_noise/noise_latents
            t_expand = t_cur.repeat(latent_model_input.shape[0] * current_num_frames)

            attn_metadata = self._build_attn_metadata(i, (current_num_frames, *current_latents.shape[-2:]),
                                                      ctx.fastvideo_args)

            with torch.autocast(device_type="cuda",
                                dtype=ctx.target_dtype,
                                enabled=ctx.autocast_enabled), \
                set_forward_context(current_timestep=i,
                                    attn_metadata=attn_metadata,
                                    forward_batch=batch):
                # Expand timestep to per-frame format [batch, num_frames] for causal model
                t_expanded_noise = t_cur * torch.ones((latent_model_input.shape[0], current_num_frames),
                                                      device=latent_model_input.device,
                                                      dtype=torch.long)

                model_kwargs = {
                    "kv_cache": ctx.get_kv_cache(t_cur),
                    "crossattn_cache": ctx.crossattn_cache,
                    "current_start": start_index * self.frame_seq_length,
                    "start_frame": start_index,
                }

                if self.use_action_module and current_model == self.transformer:
                    model_kwargs.update(kv_cache_mouse=ctx.kv_cache_mouse,
                                        kv_cache_keyboard=ctx.kv_cache_keyboard,
                                        **action_kwargs)

                pred_noise_btchw = current_model(
                    latent_model_input,
                    batch.prompt_embeds,
                    t_expanded_noise,
                    **ctx.image_kwargs,
                    **ctx.pos_cond_kwargs,
                    **model_kwargs,
                ).permute(0, 2, 1, 3, 4)

            pred_kwargs: dict[str, Any] = {
                "pred_noise": pred_noise_btchw.flatten(0, 1),
                "noise_input_latent": noise_latents.flatten(0, 1),
                "timestep": t_expand,
                "scheduler": self.scheduler,
            }
            if ctx.boundary_timestep is not None and not low_noise:
                pred_video = pred_noise_to_x_bound(boundary_timestep=torch.ones_like(t_expand) * ctx.boundary_timestep,
                                                   **pred_kwargs)
            else:
                pred_video = pred_noise_to_pred_video(**pred_kwargs)
            pred_video_btchw = pred_video.unflatten(0, pred_noise_btchw.shape[:2])

            if i < len(timesteps) - 1:
                next_timestep = timesteps[i + 1] * torch.ones([1], dtype=torch.long, device=pred_video_btchw.device)

                # Use custom noise generator if provided (for streaming), else generate
                if noise_generator is not None:
                    noise = noise_generator(pred_video_btchw.shape, pred_video_btchw.dtype, i)
                else:
                    noise = torch.randn(
                        pred_video_btchw.shape,
                        dtype=pred_video_btchw.dtype,
                        generator=(batch.generator[0] if isinstance(batch.generator, list) else batch.generator)).to(
                            pred_video_btchw.device)

                if i == last_high_noise_step:
                    noise_latents_btchw = pred_video_btchw
                else:
                    pred_video, noise = pred_video_btchw.flatten(0, 1), noise.flatten(0, 1)
                    if i < last_high_noise_step:
                        noise_latents_btchw = self.scheduler.add_noise_high(
                            pred_video, noise, next_timestep,
                            torch.ones_like(next_timestep) * ctx.boundary_timestep)
                    else:
                        noise_latents_btchw = self.scheduler.add_noise(pred_video, noise, next_timestep)
                    noise_latents_btchw = noise_latents_btchw.unflatten(0, pred_video_btchw.shape[:2])
                current_latents = noise_latents_btchw.permute(0, 2, 1, 3, 4)
            else:
                current_latents = pred_video_btchw.permute(0, 2, 1, 3, 4)

            if progress_bar is not None:
                progress_bar.update()

        return current_latents

    def _update_context_cache(
        self,
        current_latents: torch.Tensor,
        batch: ForwardBatch,
        start_index: int,
        current_num_frames: int,
        ctx: BlockProcessingContext,
        action_kwargs: dict[str, Any],
        context_noise: float,
    ) -> None:
        # Expand context timestep to per-frame format [batch, num_frames] for causal model
        t_context = torch.full([current_latents.shape[0], current_num_frames],
                               int(context_noise),
                               device=current_latents.device,
                               dtype=torch.long)
        context_bcthw = current_latents.to(ctx.target_dtype)

        with torch.autocast(device_type="cuda",
                            dtype=ctx.target_dtype,
                            enabled=ctx.autocast_enabled), \
            set_forward_context(current_timestep=0,
                                attn_metadata=None,
                                forward_batch=batch):
            shared_kwargs = {
                "crossattn_cache": ctx.crossattn_cache,
                "current_start": start_index * self.frame_seq_length,
                "start_frame": start_index,
                **ctx.image_kwargs,
                **ctx.pos_cond_kwargs,
            }
            if ctx.boundary_timestep is not None and self.transformer_2 is not None:
                self.transformer_2(context_bcthw,
                                   batch.prompt_embeds,
                                   t_context,
                                   kv_cache=ctx.kv_cache2,
                                   **shared_kwargs)

            if self.use_action_module:
                shared_kwargs.update(kv_cache_mouse=ctx.kv_cache_mouse,
                                     kv_cache_keyboard=ctx.kv_cache_keyboard,
                                     **action_kwargs)
            self.transformer(context_bcthw, batch.prompt_embeds, t_context, kv_cache=ctx.kv_cache1, **shared_kwargs)

    def streaming_reset(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        ctx = self._build_context(batch, fastvideo_args)
        b, c, _, h, w = batch.latents.shape
        ctx.noise_pool = [
            torch.randn((b, self.num_frame_per_block, c, h, w), dtype=ctx.target_dtype, device=batch.latents.device)
            for _ in range(len(ctx.timesteps) - 1)
        ]
        self._streaming_ctx = ctx
        self._streaming_initialized = True
        return batch

    def streaming_step(self,
                       keyboard_action: torch.Tensor | None = None,
                       mouse_action: torch.Tensor | None = None) -> ForwardBatch:
        if not self._streaming_initialized or self._streaming_ctx is None:
            raise RuntimeError("Streaming not initialized! Call streaming_reset first.")

        ctx = self._streaming_ctx
        if ctx.block_idx >= len(ctx.block_sizes):
            return ctx.batch

        batch = ctx.batch
        latents = batch.latents
        assert latents is not None, "latents must be set in batch"

        # Update batch with new actions for this block
        start_frame = 0 if ctx.start_index == 0 else 1 + VAE_TIME_COMPRESSION_RATIO * (ctx.start_index - 1)
        for cond, action in ((batch.keyboard_cond, keyboard_action), (batch.mouse_cond, mouse_action)):
            if action is not None:
                cond[:, start_frame:start_frame + action.shape[1]] = action.to(cond.device)

        # Create noise generator that uses pre-allocated noise pool
        def streaming_noise_generator(shape: tuple, dtype: torch.dtype, step_idx: int) -> torch.Tensor:
            if ctx.noise_pool is not None and step_idx < len(ctx.noise_pool):
                return ctx.noise_pool[step_idx][:, :shape[1], :, :, :].to(latents.device)
            # Fallback to dynamic allocation if pool not available
            generator = batch.generator[0] if isinstance(batch.generator, list) else batch.generator
            return torch.randn(shape, dtype=dtype, generator=generator).to(latents.device)

        self._denoise_block(ctx, noise_generator=streaming_noise_generator)
        return batch

    def streaming_clear(self) -> None:
        self._streaming_initialized = False
        self._streaming_ctx = None

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        result.add_check("image_embeds", batch.image_embeds, V.is_list)
        result.add_check("image_latent", batch.image_latent, V.none_or_tensor_with_dims(5))
        result.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
        result.add_check("guidance_scale", batch.guidance_scale, V.positive_float)
        result.add_check("eta", batch.eta, V.non_negative_float)
        result.add_check("generator", batch.generator, V.generator_or_list_generators)
        result.add_check("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value)
        result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds,
                         lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x))
        return result
