# SPDX-License-Identifier: Apache-2.0
import inspect
import weakref
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from tqdm.auto import tqdm

from fastvideo.attention import get_attn_backend
from fastvideo.attention.selector import component_attention_backend
from fastvideo.distributed import get_local_torch_device, get_world_group
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import TransformerLoader, UpsamplerLoader
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.platforms import AttentionBackendEnum

try:
    from fastvideo.attention.backends.vmoba import VMOBAAttentionBackend
    from fastvideo.utils import is_vmoba_available

    vmoba_attn_available = is_vmoba_available()
except ImportError:
    vmoba_attn_available = False

try:
    from fastvideo.attention.backends.video_sparse_attn import VideoSparseAttentionBackend

    vsa_available = True
except ImportError:
    vsa_available = False

logger = init_logger(__name__)

_SR_SUPPORTED_BACKENDS = (
    AttentionBackendEnum.VIDEO_SPARSE_ATTN,
    AttentionBackendEnum.VMOBA_ATTN,
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.TORCH_SDPA,
    AttentionBackendEnum.SAGE_ATTN_THREE,
)


class SRDenoisingStage(PipelineStage):
    """Denoising loop of the SR diffusion pipelines. Used by the Hunyuan15 SR pipeline."""

    def __init__(self, transformer, scheduler, upsampler, pipeline=None, vae=None) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler
        self.vae = vae
        self.upsampler = upsampler
        self.pipeline = weakref.ref(pipeline) if pipeline else None
        head_size = self.transformer.hidden_size // self.transformer.num_attention_heads
        self.attn_backend = get_attn_backend(
            head_size=head_size,
            dtype=torch.float16,  # TODO(will): hack
            supported_attention_backends=_SR_SUPPORTED_BACKENDS,  # hack
            # See DenoisingStage: use this transformer's recorded decision
            # rather than the environment.
            requested=component_attention_backend(self.transformer),
        )

    def add_noise_to_lq(self, lq_latents: torch.Tensor, strength: float = 0.7) -> torch.Tensor:
        noise = torch.randn_like(lq_latents)
        t = (torch.tensor([1000.0], device=get_local_torch_device()) * strength).reshape((1, ) * lq_latents.ndim)
        frac = t / 1000.0
        return (1 - frac) * lq_latents + frac * noise

    def _build_attn_metadata(self, step_idx: int, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> Any:
        device = get_local_torch_device()
        if vsa_available and self.attn_backend == VideoSparseAttentionBackend:
            builder_cls = self.attn_backend.get_builder_cls()
            self.attn_metadata_builder_cls = builder_cls
            if builder_cls is None:
                return None
            self.attn_metadata_builder = builder_cls()
            meta = self.attn_metadata_builder.build(  # type: ignore[call-arg]
                current_timestep=step_idx,
                raw_latent_shape=batch.raw_latent_shape[2:5],  # type: ignore[index]
                patch_size=fastvideo_args.pipeline_config.dit_config.patch_size,
                VSA_sparsity=fastvideo_args.VSA_sparsity,
                device=device,
            )
            assert meta is not None, "attn_metadata cannot be None"
            return meta
        if vmoba_attn_available and self.attn_backend == VMOBAAttentionBackend:
            builder_cls = self.attn_backend.get_builder_cls()
            self.attn_metadata_builder_cls = builder_cls
            if builder_cls is None:
                return None
            self.attn_metadata_builder = builder_cls()
            params = {
                **fastvideo_args.moba_config,
                "current_timestep": step_idx,
                "raw_latent_shape": batch.raw_latent_shape[2:5],  # type: ignore[index]
                "patch_size": fastvideo_args.pipeline_config.dit_config.patch_size,
                "device": device,
            }
            meta = self.attn_metadata_builder.build(**params)
            assert meta is not None, "attn_metadata cannot be None"
            return meta
        return None

    def _ensure_models_loaded(self, pipeline: Any, fastvideo_args: FastVideoArgs) -> None:
        if not fastvideo_args.model_loaded["transformer"]:
            self.transformer = TransformerLoader().load(fastvideo_args.model_paths["transformer"], fastvideo_args)
            if pipeline:
                pipeline.add_module("transformer", self.transformer)
            fastvideo_args.model_loaded["transformer"] = True
        if not fastvideo_args.model_loaded["upsampler"]:
            self.upsampler = UpsamplerLoader().load(fastvideo_args.model_paths["upsampler"], fastvideo_args)
            if pipeline:
                pipeline.add_module("upsampler", self.upsampler)
            fastvideo_args.model_loaded["upsampler"] = True

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipeline = self.pipeline() if self.pipeline else None
        self._ensure_models_loaded(pipeline, fastvideo_args)

        device = get_local_torch_device()
        target_dtype = torch.bfloat16
        autocast_enabled = not fastvideo_args.disable_autocast

        self.scheduler.set_shift(fastvideo_args.pipeline_config.flow_shift_sr)
        sigmas = np.linspace(1.0, 0.0, batch.num_inference_steps_sr + 1)[:-1]
        self.scheduler.set_timesteps(sigmas=sigmas, device=device)
        timesteps = self.scheduler.timesteps
        logger.info("timesteps: %s", timesteps)

        num_steps = len(timesteps)
        num_warmup = num_steps - num_steps * self.scheduler.order
        assert num_steps == batch.num_inference_steps_sr, "num_inference_steps_sr must match the number of timesteps"

        pos_cond_kwargs = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "encoder_hidden_states_2": batch.clip_embedding_pos,
                "encoder_attention_mask": batch.prompt_attention_mask,
            },
        )
        image_embeds = batch.image_embeds
        if len(image_embeds) > 0:
            assert not torch.isnan(image_embeds[0]).any(), "image_embeds contains nan"
            image_embeds = [emb.to(target_dtype) for emb in image_embeds]
        image_kwargs = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {"encoder_hidden_states_image": image_embeds},
        )

        prompt_embeds = batch.prompt_embeds
        assert not torch.isnan(prompt_embeds[0]).any(), "prompt_embeds contains nan"

        latents = batch.latents
        lq_latents = batch.lq_latents
        logger.info("lq_latents: %s", lq_latents.shape)
        logger.info("latents: %s", latents.shape)

        bsz = lq_latents.shape[0]
        lq_2d = rearrange(lq_latents, "b c f h w -> (b f) c h w")
        lq_2d = F.interpolate(lq_2d, size=latents.shape[-2:], mode="bilinear", align_corners=False)
        lq_latents = rearrange(lq_2d, "(b f) c h w -> b c f h w", b=bsz)
        lq_latents = self.upsampler(lq_latents.to(dtype=torch.float32, device=device)).to(dtype=latents.dtype)
        lq_latents = self.add_noise_to_lq(lq_latents, 0.7)

        b, c, f, h, w = lq_latents.shape
        mask_ones = torch.ones((b, 1, f, h, w), device=lq_latents.device)
        lq_cond = torch.concat([lq_latents, mask_ones], dim=1).to(target_dtype)
        base_cond = torch.cat([batch.video_latent, torch.zeros_like(latents)], dim=1).to(target_dtype)
        condition = torch.concat([base_cond, lq_cond], dim=1)

        zero_lq_condition = condition.clone()
        zero_lq_condition[:, c + 1:2 * c + 1] = 0
        zero_lq_condition[:, 2 * c + 1] = 0

        assert latents.shape[0] == 1, "only support batch size 1"
        cfg_scale = fastvideo_args.pipeline_config.embedded_cfg_scale

        with self.progress_bar(total=num_steps) as progress_bar:
            for idx, t in enumerate(timesteps):
                if getattr(self, "interrupt", False):
                    continue

                if t < 1000 * 0.7:
                    condition = zero_lq_condition
                model_input = torch.concat([latents, condition], dim=1)
                assert not torch.isnan(model_input).any(), "latent_model_input contains nan"

                bsz_in = model_input.shape[0]
                t_expand = t.repeat(bsz_in)
                next_t = torch.tensor([0.0], device=device) if idx == num_steps - 1 else timesteps[idx + 1]
                timesteps_r = next_t.repeat(bsz_in)
                model_input = self.scheduler.scale_model_input(model_input, t)

                guidance_expand = (
                    torch.tensor([cfg_scale] * bsz_in, dtype=torch.float32, device=device).to(target_dtype) *
                    1000.0 if cfg_scale is not None else None)

                with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_enabled):
                    attn_metadata = self._build_attn_metadata(idx, batch, fastvideo_args)
                    batch.is_cfg_negative = False
                    with set_forward_context(current_timestep=idx, attn_metadata=attn_metadata, forward_batch=batch):
                        noise_pred = self.transformer(
                            model_input,
                            prompt_embeds,
                            t_expand,
                            guidance=guidance_expand,
                            timestep_r=timesteps_r,
                            **pos_cond_kwargs,
                            **image_kwargs,
                        )
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if idx == num_steps - 1 or ((idx + 1) > num_warmup and
                                            (idx + 1) % self.scheduler.order == 0 and progress_bar is not None):
                    progress_bar.update()

        batch.latents = latents

        if torch.backends.mps.is_available():
            logger.info("Memory before deallocating transformer: %s", torch.mps.current_allocated_memory())
            del self.transformer
            if pipeline is not None and "transformer" in pipeline.modules:
                del pipeline.modules["transformer"]
            fastvideo_args.model_loaded["transformer"] = False
            logger.info("Memory after deallocating transformer: %s", torch.mps.current_allocated_memory())

        return batch

    def prepare_extra_func_kwargs(self, func, kwargs) -> dict[str, Any]:
        params = set(inspect.signature(func).parameters)
        return {k: v for k, v in kwargs.items() if k in params}

    def progress_bar(self, iterable: Iterable | None = None, total: int | None = None) -> tqdm:
        # Rank 0 leaves `disable` unset so that tqdm still honours TQDM_DISABLE there.
        if get_world_group().local_rank == 0:
            return tqdm(iterable=iterable, total=total)
        return tqdm(iterable=iterable, total=total, disable=True)

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)])
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
        result.add_check("image_embeds", batch.image_embeds, V.is_list)
        result.add_check("image_latent", batch.image_latent, V.none_or_tensor_with_dims(5))
        result.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
        result.add_check("guidance_scale", batch.guidance_scale, V.positive_float)
        result.add_check("eta", batch.eta, V.non_negative_float)
        result.add_check("generator", batch.generator, V.generator_or_list_generators)
        result.add_check("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value)
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x),
        )
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        return result
