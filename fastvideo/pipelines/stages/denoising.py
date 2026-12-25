# SPDX-License-Identifier: Apache-2.0
import inspect
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from tqdm.auto import tqdm

import fastvideo.envs as envs
from fastvideo.attention import get_attn_backend
from fastvideo.attention.selector import component_attention_backend
from fastvideo.distributed import get_local_torch_device, get_world_group
from fastvideo.fastvideo_args import FastVideoArgs, dit_compile_uses_cudagraphs
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.loader.component_loader import TransformerLoader
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.profiler import profiler_region
from fastvideo.utils import dict_to_3d_list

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

_SUPPORTED_BACKENDS = (
    AttentionBackendEnum.VIDEO_SPARSE_ATTN,
    AttentionBackendEnum.BSA_ATTN,
    AttentionBackendEnum.VMOBA_ATTN,
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.TORCH_SDPA,
    AttentionBackendEnum.SAGE_ATTN_THREE,
    AttentionBackendEnum.ATTN_QAT_INFER,
)


@dataclass
class DenoisingState:
    """Request-local inputs reused by the dense sampling loop."""
    latents: torch.Tensor
    video_padding: torch.Tensor | None = None


def _ensure_transformer(stage: Any, fastvideo_args: FastVideoArgs) -> Any:
    pipe = stage.pipeline() if stage.pipeline else None
    if not fastvideo_args.model_loaded["transformer"]:
        stage.transformer = TransformerLoader().load(fastvideo_args.model_paths["transformer"], fastvideo_args)
        if pipe:
            pipe.add_module("transformer", stage.transformer)
        fastvideo_args.model_loaded["transformer"] = True
    return pipe


def _infer_model_dtype(model: Any, fallback: torch.dtype = torch.bfloat16) -> torch.dtype:
    """Dtype of the first non-fp32 parameter: FSDP-wrapped models may report fp32 via
    next(parameters()) even when the physical weights are bf16."""
    for p in model.parameters():
        if p.dtype != torch.float32:
            return p.dtype
    return fallback


def _resolve_timesteps(scheduler: Any, batch: ForwardBatch, device: torch.device) -> torch.Tensor:
    if batch.timesteps is None:
        scheduler.set_timesteps(batch.num_inference_steps, device=device)
        return scheduler.timesteps
    return batch.timesteps.to(device)


def _resolve_batch_fps(fps: Any, device: torch.device, dtype: torch.dtype, default: int = 24) -> torch.Tensor:
    if fps is None:
        return torch.full((1, ), default, device=device, dtype=dtype)
    t = torch.as_tensor(fps, device=device, dtype=dtype).reshape(-1)
    if t.numel() != 1:
        # The Cosmos25 RoPE builds one batch-independent (T * H * W, D) table
        # (see cosmos2_5.py), so the DiT consumes a single shared fps
        # value per forward pass, never one value per sample.
        if not torch.equal(t, t[:1].expand_as(t)):
            raise ValueError(f"fps must be one shared value for the whole batch; got {t.tolist()}")
        t = t[:1]
    return t


def _call_cosmos25_dit(
    transformer: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    fps: torch.Tensor,
    condition_mask: torch.Tensor,
    padding_mask: torch.Tensor,
) -> Any:
    """Raw transformer output. The Cosmos 2.5 DiT returns a bare tensor even for ``return_dict=False``, so
    callers decide: ``[0]`` drops the batch dimension there, ``_unwrap_output`` keeps it."""
    return transformer(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=timestep,
        fps=fps,
        condition_mask=condition_mask,
        padding_mask=padding_mask,
        return_dict=False,
    )


def _unwrap_output(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple | list) else out


def _assert_finite_rollout(tensor: torch.Tensor, label: str) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{label} produced non-finite latents; refusing to "
                                 "silently substitute NaN/Inf values into the decoded video")


def _release_layerwise_offload(model: Any) -> None:
    if model is not None:
        mgr = getattr(model, "_layerwise_offload_manager", None)
        if mgr is not None and getattr(mgr, "enabled", False):
            mgr.release_all()


class DenoisingStage(PipelineStage):
    performance_component_metric = "dit_time_s"

    def __init__(self, transformer, scheduler, pipeline=None, transformer_2=None, vae=None) -> None:
        super().__init__()
        self.transformer = transformer
        self.transformer_2 = transformer_2
        self.scheduler = scheduler
        self.vae = vae
        self.pipeline = weakref.ref(pipeline) if pipeline else None
        self.attn_backend = get_attn_backend(
            head_size=self.transformer.hidden_size // self.transformer.num_attention_heads,
            dtype=torch.float16,  # TODO(will): hack
            supported_attention_backends=_SUPPORTED_BACKENDS,  # hack
            # Build metadata for the backend this transformer actually resolved
            # instead of re-deriving it from the environment. The two agreed
            # only when the request arrived via the env var: a request passed as
            # `attention_backend` reached the layers but never this stage.
            requested=component_attention_backend(self.transformer),
        )

    def _build_step_attn_metadata(self, step_idx: int, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> Any:
        is_vsa = vsa_available and self.attn_backend == VideoSparseAttentionBackend
        is_moba = not is_vsa and vmoba_attn_available and self.attn_backend == VMOBAAttentionBackend
        if not (is_vsa or is_moba):
            return None
        builder_cls = self.attn_backend.get_builder_cls()
        self.attn_metadata_builder_cls = builder_cls
        if builder_cls is None:
            return None
        self.attn_metadata_builder = builder_cls()
        kw: dict[str, Any] = {
            "current_timestep": step_idx,
            "raw_latent_shape": batch.raw_latent_shape[2:5],
            "patch_size": fastvideo_args.pipeline_config.dit_config.patch_size,
            "device": get_local_torch_device(),
        }
        if is_vsa:
            kw["VSA_sparsity"] = fastvideo_args.VSA_sparsity
        else:
            kw = {**fastvideo_args.moba_config, **kw}
        meta = self.attn_metadata_builder.build(**kw)
        assert meta is not None, "attn_metadata cannot be None"
        return meta

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        pipe = _ensure_transformer(self, fastvideo_args)
        step_kw = self.prepare_extra_func_kwargs(self.scheduler.step, {"generator": batch.generator, "eta": batch.eta})

        target_dtype = torch.bfloat16
        dit_cfg = fastvideo_args.pipeline_config.dit_config
        # `is_flux` gates four behaviors that exist because Flux2's transformer
        # forward() does things internally that the generic pipeline must undo or
        # match. These are architectural facts about the Flux2 transformer, not
        # tunable precision policies (those live in config:
        # DiTArchConfig.cast_prompt_embeds_to_dit_dtype and
        # PipelineConfig.scheduler_step_in_fp32).
        #   1. env-var bf16-reduced-precision matmul disable (4-step Klein drift)
        #   2. autocast disabled (Flux2 long-sequence attention breaks parity under autocast)
        #   3. guidance: skip the external x1000 (Flux2 multiplies guidance by 1000 internally)
        #   4. timestep: divide by 1000 with cast-before-divide (Flux2 multiplies timestep by 1000 internally)
        #
        # Contract: `prefix == "Flux"` is set ONLY by Flux2 (fastvideo/configs/
        # models/dits/flux_2.py). No other model uses that prefix, so this exact
        # match cannot false-positive. A future Flux variant that needs the same
        # compensations must either set prefix == "Flux" too, OR (preferred) these
        # gates should graduate to arch-config declarations like the precision
        # policies above.
        is_flux = getattr(dit_cfg, "prefix", "") == "Flux"
        if is_flux and envs.FASTVIDEO_FLUX2_DISABLE_BF16_REDUCED_PRECISION_REDUCTION.get():
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        autocast_on = (target_dtype != torch.float32) and not fastvideo_args.disable_autocast and not is_flux
        sched_fp32 = getattr(fastvideo_args.pipeline_config, "scheduler_step_in_fp32", False)
        dev = get_local_torch_device()

        timesteps = batch.timesteps
        if timesteps is None:
            raise ValueError("Timesteps must be provided")
        num_steps = batch.num_inference_steps
        warmup_steps = len(timesteps) - num_steps * self.scheduler.order

        img_embeds = batch.image_embeds
        if len(img_embeds) > 0:
            assert not torch.isnan(img_embeds[0]).any(), "image_embeds contains nan"
            img_embeds = [e.to(target_dtype) for e in img_embeds]

        for k in ("flux2_txt_ids", "flux2_img_ids"):
            v = batch.extra.get(k)
            if torch.is_tensor(v):
                batch.extra[k] = v.to(device=dev)

        shared_kw = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "encoder_hidden_states_image": img_embeds,
                "mask_strategy": dict_to_3d_list(None, t_max=50, l_max=60, h_max=24),
                "mouse_cond": batch.mouse_cond,
                "keyboard_cond": batch.keyboard_cond,
                "c2ws_plucker_emb": batch.c2ws_plucker_emb,
                "txt_ids": batch.extra.get("flux2_txt_ids"),
                "img_ids": batch.extra.get("flux2_img_ids"),
            },
        )
        pos_cond_kw = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "encoder_hidden_states_2": batch.clip_embedding_pos,
                "encoder_attention_mask": batch.prompt_attention_mask
            },
        )
        neg_cond_kw = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "encoder_hidden_states_2": batch.clip_embedding_neg,
                "encoder_attention_mask": batch.negative_attention_mask
            },
        )
        anim_pos_kw, anim_neg_kw = self._animate_conditioning_kwargs(batch)

        cast_embeds = getattr(dit_cfg, "cast_prompt_embeds_to_dit_dtype", False)

        def cast_fn(embeds: list[torch.Tensor]) -> list[torch.Tensor]:
            if not cast_embeds:
                return embeds
            return [e.to(device=dev, dtype=target_dtype) if torch.is_tensor(e) else e for e in embeds]

        prompt_embeds = cast_fn(batch.prompt_embeds)
        assert not torch.isnan(prompt_embeds[0]).any(), "prompt_embeds contains nan"
        neg_prompt_embeds = None
        if batch.do_classifier_free_guidance:
            assert batch.negative_prompt_embeds is not None
            neg_prompt_embeds = cast_fn(batch.negative_prompt_embeds)
            assert not torch.isnan(neg_prompt_embeds[0]).any(), "neg_prompt_embeds contains nan"

        state = self.prepare_denoising(batch, fastvideo_args, target_dtype)
        latents = state.latents
        extra_pos_kw, extra_neg_kw = self.prepare_model_kwargs(batch, fastvideo_args)

        use_meanflow = getattr(self.transformer.config, "use_meanflow", False)
        emb_cfg = fastvideo_args.pipeline_config.embedded_cfg_scale
        if is_flux and emb_cfg is not None:
            emb_cfg = batch.guidance_scale
        guidance_exp = (torch.tensor([emb_cfg] * latents.shape[0], dtype=torch.float32,
                                     device=get_local_torch_device()).to(target_dtype) *
                        (1.0 if is_flux else 1000.0) if emb_cfg is not None else None)

        # CFG gating / stale-uncond reuse (Adaptive Guidance LinearAG variant,
        # Castillo et al. 2023). When envs.FASTVIDEO_CFG_GATE_STEP < 1.0, the
        # uncond forward is skipped after the gating step and the guidance delta
        # (cond - uncond) is reused from the last fresh compute. See envs.py.
        gate_frac = envs.FASTVIDEO_CFG_GATE_STEP.get()
        if not 0.0 <= gate_frac <= 1.0:
            raise ValueError(f"FASTVIDEO_CFG_GATE_STEP must be in [0.0, 1.0], got {gate_frac!r}. "
                             "Use 1.0 (default) to disable; lower values trade quality for speed.")
        gate_on = gate_frac < 1.0 and batch.do_classifier_free_guidance
        is_rank0 = get_world_group().local_rank == 0
        # Use len(timesteps), not num_inference_steps: for schedulers with order > 1
        # (e.g. DPM-Solver++ 2M, Heun) len(timesteps) is a multiple of it, and the
        # gate would fire at fraction/order of the loop instead of fraction.
        gate_step = int(len(timesteps) * gate_frac) if gate_on else len(timesteps) + 1  # + 1 never gates
        if gate_on and is_rank0:
            logger.info("CFG gating enabled: fraction=%.3f, gate_step=%d/%d", gate_frac, gate_step, len(timesteps))
            if batch.guidance_rescale > 0.0:
                # guidance_rescale rescales CFG output stats to match cond stats
                # (Lin et al. §3.4), which a stale delta no longer guarantees.
                logger.warning(
                    "CFG gating (fraction=%.3f) combined with guidance_rescale=%.3f is unvalidated; "
                    "quality may degrade beyond CFG-gating-alone expectations.",
                    gate_frac,
                    batch.guidance_rescale,
                )

        cached_delta: torch.Tensor | None = None
        cached_model_id: int | None = None
        n_fresh = n_reused = n_invalidated = 0
        traj_t: list[torch.Tensor] = []
        traj_lat: list[torch.Tensor] = []

        with profiler_region("inference_denoising"), self.progress_bar(total=num_steps) as pbar:
            for idx, t in enumerate(timesteps):
                if getattr(self, "interrupt", False):
                    continue

                model, cur_guidance = self.select_model(t, batch, fastvideo_args, state)
                # Without a mark, cudagraph trees start a new generation on
                # every compiled call, so a replay can overwrite outputs the
                # step still reads. Asked of the selected model, not the args:
                # Wan 2.2 swaps DiTs mid-loop. select_model moves devices but
                # never calls the model, so the mark still precedes the call.
                if dit_compile_uses_cudagraphs(model):
                    torch.compiler.cudagraph_mark_step_begin()

                model_in = self.prepare_model_input(latents, batch, target_dtype, state)
                assert not torch.isnan(model_in).any(), "latent_model_input contains nan"
                t_exp = self.prepare_timestep(t, model_in, batch, state)
                cur_dev = get_local_torch_device()
                # Gate 4: Flux2 transformer multiplies timestep by 1000 internally, so
                # the pipeline must pass timestep/1000 (matching Diffusers).
                # Diffusers casts to the latent dtype before the division; doing
                # the division in fp32 first changes BF16 rounding for the final
                # Klein timestep and breaks latent parity.
                t_exp = t_exp.to(device=cur_dev, dtype=model_in.dtype) / 1000.0 if is_flux else t_exp.to(cur_dev)

                t_r = ((torch.tensor([0.0], device=cur_dev) if idx == len(timesteps) -
                        1 else timesteps[idx + 1]).repeat(model_in.shape[0]) if use_meanflow else None)
                t_r_kw = self.prepare_extra_func_kwargs(self.transformer.forward, {"timestep_r": t_r})
                model_in = self.scheduler.scale_model_input(model_in, t)

                with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_on):
                    attn_meta = self._build_step_attn_metadata(idx, batch, fastvideo_args)
                    batch.is_cfg_negative = False
                    with set_forward_context(current_timestep=idx, attn_metadata=attn_meta, forward_batch=batch):
                        noise_pred = model(
                            model_in,
                            prompt_embeds,
                            t_exp,
                            guidance=guidance_exp,
                            **shared_kw,
                            **pos_cond_kw,
                            **t_r_kw,
                            **anim_pos_kw,
                            **extra_pos_kw,
                        )

                    if batch.do_classifier_free_guidance:
                        # The cached delta is tied to the model that produced it;
                        # reusing it across the Wan2.2 high/low-noise expert switch
                        # is silently wrong.
                        if cached_model_id is not None and cached_model_id != id(model):
                            cached_delta = None
                            cached_model_id = None
                            n_invalidated += 1

                        noise_text = noise_pred
                        if idx >= gate_step and cached_delta is not None:
                            # uncond + s * (cond - uncond) = cond + (s - 1) * (cond - uncond)
                            noise_pred = noise_text + (cur_guidance - 1.0) * cached_delta
                            n_reused += 1
                        else:
                            batch.is_cfg_negative = True
                            with set_forward_context(current_timestep=idx, attn_metadata=attn_meta,
                                                     forward_batch=batch):
                                noise_uncond = model(
                                    model_in,
                                    neg_prompt_embeds,
                                    t_exp,
                                    guidance=guidance_exp,
                                    **shared_kw,
                                    **neg_cond_kw,
                                    **t_r_kw,
                                    **anim_neg_kw,
                                    **extra_neg_kw,
                                )
                            n_fresh += 1
                            if gate_step <= len(timesteps):
                                cached_delta = noise_text - noise_uncond
                                cached_model_id = id(model)
                                noise_pred = noise_uncond + cur_guidance * cached_delta
                            else:
                                noise_pred = noise_uncond + cur_guidance * (noise_text - noise_uncond)

                        if batch.guidance_rescale > 0.0:
                            noise_pred = self.rescale_noise_cfg(noise_pred,
                                                                noise_text,
                                                                guidance_rescale=batch.guidance_rescale)
                        noise_pred = self.finish_guidance(noise_pred, noise_text, batch, fastvideo_args)

                noise_pred = self.prepare_scheduler_model_output(noise_pred, state)
                if sched_fp32:
                    # Diffusers-style: fp32 Euler update outside autocast avoids BF16 drift.
                    latents = self.scheduler.step(noise_pred, t, latents, **step_kw, return_dict=False)[0]
                else:
                    with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_on):
                        latents = self.scheduler.step(noise_pred, t, latents, **step_kw, return_dict=False)[0]
                latents = self.finish_step(latents, state)

                if batch.return_trajectory_latents:
                    traj_t.append(t)
                    traj_lat.append(latents)

                if idx == len(timesteps) - 1 or ((idx + 1) > warmup_steps and
                                                 (idx + 1) % self.scheduler.order == 0 and pbar is not None):
                    pbar.update()

        # Emitted even when gating is off so users can confirm the env var is wired through.
        if is_rank0 and batch.do_classifier_free_guidance:
            logger.info(
                "CFG gating summary: fraction=%.3f gate_step=%d/%d fresh_uncond=%d reused=%d invalidations=%d",
                gate_frac,
                gate_step if gate_on else -1,
                len(timesteps),
                n_fresh,
                n_reused,
                n_invalidated,
            )

        if traj_lat:
            batch.trajectory_latents = torch.stack(traj_lat, dim=1).cpu()
            batch.trajectory_timesteps = torch.stack(traj_t, dim=0).cpu()

        batch.latents = latents

        if fastvideo_args.dit_layerwise_offload:
            _release_layerwise_offload(self.transformer)
            _release_layerwise_offload(self.transformer_2)

        if torch.backends.mps.is_available():
            logger.info("Memory before deallocating transformer: %s", torch.mps.current_allocated_memory())
            del self.transformer
            if pipe is not None and "transformer" in pipe.modules:
                del pipe.modules["transformer"]
            fastvideo_args.model_loaded["transformer"] = False
            logger.info("Memory after deallocating transformer: %s", torch.mps.current_allocated_memory())

        return batch

    def _animate_conditioning_kwargs(self, batch: ForwardBatch) -> tuple[dict[str, Any], dict[str, Any]]:
        """(conditional, unconditional) kwargs for pose/face-driven models (Wan-Animate); empty for all others.

        The unconditional variant keeps the pose and blanks the face crops to -1
        (black in the [-1, 1] pixel range), matching diffusers' WanAnimatePipeline
        (``face * 0 - 1``).
        """
        pos = self.prepare_extra_func_kwargs(
            self.transformer.forward,
            {
                "pose_latents": batch.pose_latents,
                "face_pixel_values": batch.face_pixel_values
            },
        )
        neg = dict(pos)
        if neg.get("face_pixel_values") is not None:
            neg["face_pixel_values"] = torch.full_like(neg["face_pixel_values"], -1.0)
        return pos, neg

    def prepare_denoising(self, batch, fastvideo_args, target_dtype) -> DenoisingState:
        latents = batch.latents
        assert latents is not None
        assert latents.shape[0] == 1, "only support batch size 1"
        return DenoisingState(
            latents=latents,
            video_padding=torch.zeros_like(latents) if batch.video_latent is not None else None,
        )

    def prepare_model_kwargs(self, batch, fastvideo_args) -> tuple[dict[str, Any], dict[str, Any]]:
        """Step-invariant transformer kwargs as (conditional, unconditional).

        Family stages add named conditioning here (Wan-S2V's audio, reference
        and motion latents) without the shared loop learning about it.
        """
        return {}, {}

    def activate_transformer(self, model, inactive_model, fastvideo_args) -> None:
        """Keep CPU/layerwise/FSDP offload decisions independent of the sampling recipe."""
        assert model is not None, "current_model is None"
        if fastvideo_args.dit_cpu_offload and not fastvideo_args.dit_layerwise_offload:
            if inactive_model is not None and next(inactive_model.parameters()).device.type == "cuda":
                inactive_model.to("cpu")
            if not fastvideo_args.use_fsdp_inference and next(model.parameters()).device.type == "cpu":
                model.to(get_local_torch_device())

    def select_model(self, timestep, batch, fastvideo_args, state) -> tuple[Any, float]:
        self.activate_transformer(self.transformer, self.transformer_2, fastvideo_args)
        return self.transformer, batch.guidance_scale

    def prepare_model_input(self, latents, batch, target_dtype, state) -> torch.Tensor:
        out = latents.to(target_dtype)
        if batch.video_latent is not None:
            out = torch.cat([out, batch.video_latent, state.video_padding], dim=1)
        elif batch.image_latent is not None:
            out = torch.cat([out, batch.image_latent], dim=1)
        return out.to(target_dtype)

    def prepare_timestep(self, timestep, latent_model_input, batch, state) -> torch.Tensor:
        return timestep.repeat(latent_model_input.shape[0])

    def finish_guidance(self, noise_pred, noise_pred_text, batch, fastvideo_args) -> torch.Tensor:
        """The guided prediction handed on to the scheduler; a model overrides it to keep part of the output out of CFG."""
        return noise_pred

    def prepare_scheduler_model_output(self, noise_pred, state) -> torch.Tensor:
        """The model output handed to the scheduler step, which returns the next latents in its dtype."""
        return noise_pred

    def finish_step(self, latents, state) -> torch.Tensor:
        return latents

    def prepare_extra_func_kwargs(self, func, kwargs) -> dict[str, Any]:
        accepted = inspect.signature(func).parameters
        return {k: v for k, v in kwargs.items() if k in accepted}

    def progress_bar(self, iterable: Iterable | None = None, total: int | None = None) -> tqdm:
        # Rank 0 leaves `disable` unset so that tqdm still honours TQDM_DISABLE there.
        if get_world_group().local_rank == 0:
            return tqdm(iterable=iterable, total=total)
        return tqdm(iterable=iterable, total=total, disable=True)

    def rescale_noise_cfg(self, noise_cfg, noise_pred_text, guidance_rescale=0.0) -> torch.Tensor:
        """Rescale the guided prediction, based on "Common Diffusion Noise Schedules and Sample Steps are
        Flawed" (https://arxiv.org/pdf/2305.08891.pdf), Section 3.4."""
        std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
        std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
        rescaled = noise_cfg * (std_text / std_cfg)
        return guidance_rescale * rescaled + (1 - guidance_rescale) * noise_cfg

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        for name, val, chk in (
            ("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)]),
            ("latents", batch.latents, [V.is_tensor, V.with_dims(5)]),
            ("prompt_embeds", batch.prompt_embeds, V.list_not_empty),
            ("image_embeds", batch.image_embeds, V.is_list),
            ("image_latent", batch.image_latent, V.none_or_tensor_with_dims(5)),
            ("num_inference_steps", batch.num_inference_steps, V.positive_int),
            ("guidance_scale", batch.guidance_scale, V.positive_float),
            ("eta", batch.eta, V.non_negative_float),
            ("generator", batch.generator, V.generator_or_list_generators),
            ("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value),
            ("negative_prompt_embeds", batch.negative_prompt_embeds,
             lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x)),
        ):
            res.add_check(name, val, chk)
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult().add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])


class CosmosDenoisingStage(DenoisingStage):
    """Uses FlowMatchEulerDiscreteScheduler with manual EDM preconditioning (c_in, c_skip, c_out) to match the
    pretrained Cosmos model's training convention."""

    def __init__(self, transformer, scheduler, pipeline=None) -> None:
        super().__init__(transformer, scheduler, pipeline)

    def _run_transformer(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        condition_mask: torch.Tensor,
        padding_mask: torch.Tensor,
        target_dtype: torch.dtype,
        step_index: int,
        batch: ForwardBatch,
    ) -> torch.Tensor:
        with set_forward_context(current_timestep=step_index, attn_metadata=None, forward_batch=batch):
            return _call_cosmos25_dit(
                self.transformer,
                hidden_states.to(target_dtype),
                encoder_hidden_states.to(target_dtype),
                timestep.to(target_dtype),
                24,
                condition_mask,
                padding_mask,
            )[0]

    def _edm_x0_branch(
        self,
        latents: torch.Tensor,
        cond_lat: torch.Tensor | None,
        indicator: torch.Tensor | None,
        aug_ge: bool,
        aug_sigma: torch.Tensor,
        coeffs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        t_exp: torch.Tensor,
        text_embeds: torch.Tensor,
        cond_mask: torch.Tensor,
        pad_mask: torch.Tensor,
        target_dtype: torch.dtype,
        step_idx: int,
        batch: ForwardBatch,
    ) -> torch.Tensor:
        c_in, c_in_aug, c_skip, c_out = coeffs
        eff_ind = indicator * 0 if indicator is not None and aug_ge else indicator
        branch_lat = latents.clone()
        if eff_ind is not None and cond_lat is not None:
            aug = (cond_lat + torch.randn_like(latents, dtype=torch.float32) * aug_sigma[:, None, None, None, None])
            branch_lat = eff_ind * (aug * c_in_aug / c_in) + (1 - eff_ind) * branch_lat

        pred = self._run_transformer(branch_lat * c_in, t_exp, text_embeds, cond_mask, pad_mask, target_dtype, step_idx,
                                     batch)
        x0 = c_skip * latents + c_out * pred.float()
        return eff_ind * cond_lat + (1 - eff_ind) * x0 if eff_ind is not None and cond_lat is not None else x0

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _ensure_transformer(self, fastvideo_args)
        inner = self.transformer.module if hasattr(self.transformer, "module") else self.transformer
        target_dtype = next(inner.parameters()).dtype
        autocast_on = target_dtype != torch.float32 and not fastvideo_args.disable_autocast

        latents = batch.latents
        steps = batch.num_inference_steps
        guidance_scale = batch.guidance_scale
        do_cfg = batch.do_classifier_free_guidance and batch.negative_prompt_embeds is not None
        sigma_data = float(getattr(self.scheduler.config, "sigma_data", 1.0))

        self.scheduler.set_timesteps(steps, device=latents.device)
        timesteps = self.scheduler.timesteps
        # Clamp terminal sigma to sigma_min (avoid zero).
        if getattr(self.scheduler.config, "final_sigmas_type", None) == "sigma_min" and len(self.scheduler.sigmas) > 1:
            self.scheduler.sigmas[-1] = self.scheduler.sigmas[-2]

        cond_lat = getattr(batch, "conditioning_latents", None)
        cond_ind = getattr(batch, "cond_indicator", None)
        uncond_ind = getattr(batch, "uncond_indicator", None)
        aug_sigma = torch.tensor([0.001], device=latents.device, dtype=torch.float32)
        pad_mask = torch.zeros(1, 1, batch.height, batch.width, device=latents.device, dtype=target_dtype)

        cm, um = getattr(batch, "cond_mask", None), getattr(batch, "uncond_mask", None)
        cond_mask = cm.to(target_dtype) if cm is not None else torch.zeros(
            latents.shape[0], 1, *latents.shape[2:], device=latents.device, dtype=target_dtype)
        # A missing cond_mask also discards uncond_mask: both passes then use zeros.
        uncond_mask = um.to(target_dtype) if cm is not None and um is not None else cond_mask

        with self.progress_bar(total=steps) as pbar:
            for idx, t in enumerate(timesteps):
                if getattr(self, "interrupt", False):
                    continue
                sigma = self.scheduler.sigmas[idx]
                denom = sigma**2 + sigma_data**2
                coeffs = (
                    1.0 / denom**0.5,
                    1.0 / (aug_sigma**2 + sigma_data**2)**0.5,
                    sigma_data**2 / denom,
                    sigma * sigma_data / denom**0.5,
                )
                # The model expects timestep = sigma * 1000
                # (FlowMatchEulerDiscreteScheduler convention).
                t_exp = t.expand(latents.shape[0]).to(target_dtype)
                aug_ge = bool(aug_sigma >= sigma)

                with torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_on):
                    cond_x0 = self._edm_x0_branch(
                        latents,
                        cond_lat,
                        cond_ind,
                        aug_ge,
                        aug_sigma,
                        coeffs,
                        t_exp,
                        batch.prompt_embeds[0],
                        cond_mask,
                        pad_mask,
                        target_dtype,
                        idx,
                        batch,
                    )
                    if do_cfg:
                        uncond_x0 = self._edm_x0_branch(
                            latents,
                            cond_lat,
                            uncond_ind,
                            aug_ge,
                            aug_sigma,
                            coeffs,
                            t_exp,
                            batch.negative_prompt_embeds[0],
                            uncond_mask,
                            pad_mask,
                            target_dtype,
                            idx,
                            batch,
                        )
                        final_x0 = cond_x0 + guidance_scale * (cond_x0 - uncond_x0)
                    else:
                        final_x0 = cond_x0

                vel = (latents - final_x0) / sigma.clamp(min=1e-6)
                latents = self.scheduler.step(vel, t, latents, return_dict=False)[0]
                pbar.update()

        batch.latents = latents
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        res = VerificationResult()
        for name, val, chk in (
            ("latents", batch.latents, [V.is_tensor, V.with_dims(5)]),
            ("prompt_embeds", batch.prompt_embeds, V.list_not_empty),
            ("num_inference_steps", batch.num_inference_steps, V.positive_int),
            ("guidance_scale", batch.guidance_scale, V.positive_float),
            ("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value),
            ("negative_prompt_embeds", batch.negative_prompt_embeds,
             lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x)),
        ):
            res.add_check(name, val, chk)
        return res

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult().add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])


class Cosmos25DenoisingStage(CosmosDenoisingStage):
    """Denoising stage for Cosmos 2.5 DiT (expects 1D/2D timestep, not 5D)."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _ensure_transformer(self, fastvideo_args)
        step_kw = self.prepare_extra_func_kwargs(self.scheduler.step, {"generator": batch.generator, "eta": batch.eta})
        target_dtype = _infer_model_dtype(self.transformer)
        autocast_on = target_dtype != torch.float32 and not fastvideo_args.disable_autocast

        latents = batch.latents
        if latents is None:
            raise ValueError("latents must be provided for Cosmos25DenoisingStage")
        guidance_scale = batch.guidance_scale
        timesteps = _resolve_timesteps(self.scheduler, batch, latents.device)

        if batch.fps is None:
            gen = batch.generator[0] if isinstance(batch.generator, list) and batch.generator else batch.generator
            fps_t = torch.randint(16,
                                  32, (1, ),
                                  generator=gen if isinstance(gen, torch.Generator) else None,
                                  device=latents.device).float().to(dtype=target_dtype)
        else:
            fps_t = torch.tensor([batch.fps], device=latents.device, dtype=target_dtype)

        lat_4d = latents[0]
        cond_lat: Any = getattr(batch, "conditioning_latents", None)
        cond_ind = getattr(batch, "cond_indicator", None)
        is_cond = cond_lat is not None

        raw_cm, raw_pm = getattr(batch, "cond_mask", None), getattr(batch, "padding_mask", None)
        cond_mask = (raw_cm.to(target_dtype) if isinstance(raw_cm, torch.Tensor) else torch.zeros(
            1, 1, *lat_4d.shape[1:], device=latents.device, dtype=target_dtype))
        pad_mask = (raw_pm.to(target_dtype) if isinstance(raw_pm, torch.Tensor) else torch.full(
            (1, 1, lat_4d.shape[2], lat_4d.shape[3]),
            0.0 if is_cond else 1.0,
            device=latents.device,
            dtype=target_dtype))

        init_noise = lat_4d.clone().to(torch.float32)
        lat_4d = lat_4d.to(torch.float32)
        clamp_each = bool(getattr(fastvideo_args.pipeline_config, "cosmos25_clamp_every_step",
                                  True)) if is_cond else False

        with self.progress_bar(total=len(timesteps)) as pbar:
            for idx, t in enumerate(timesteps):
                if getattr(self, "interrupt", False):
                    break
                t_val = float(t)
                if is_cond:
                    t_frames = int(lat_4d.shape[1])
                    ts = torch.full((1, t_frames), t_val * 0.001, device=latents.device, dtype=torch.float32)
                    if cond_ind is not None and t_frames > 0:
                        mask_t = cond_ind[0, 0, :t_frames, 0, 0] > 0.5
                        if bool(mask_t.any().item()):
                            ts[0, mask_t] = 0.1
                else:
                    ts = torch.tensor([[t_val * 0.001]], device=latents.device, dtype=target_dtype)

                # Conditioned runs: replace x_t with GT x0 on the conditioned frames.
                if is_cond and cond_ind is not None and (clamp_each or idx == 0):
                    ind_4d = cond_ind[0].to(torch.float32)
                    lat_4d = cond_lat[0].to(torch.float32) * ind_4d + lat_4d * (1 - ind_4d)

                hidden = lat_4d.unsqueeze(0).to(target_dtype)
                with (
                        set_forward_context(current_timestep=int(t_val), attn_metadata=None, forward_batch=batch),
                        torch.autocast(device_type="cuda", dtype=target_dtype, enabled=autocast_on),
                ):
                    cond_v = _call_cosmos25_dit(self.transformer, hidden, batch.prompt_embeds[0].to(target_dtype), ts,
                                                fps_t, cond_mask, pad_mask)[0]
                    if batch.do_classifier_free_guidance and batch.negative_prompt_embeds:
                        uncond_v = _call_cosmos25_dit(
                            self.transformer,
                            hidden,
                            batch.negative_prompt_embeds[0].to(target_dtype),
                            ts,
                            fps_t,
                            cond_mask,
                            pad_mask,
                        )[0]
                        vel = (cond_v if is_cond else uncond_v) + guidance_scale * (cond_v - uncond_v)
                    else:
                        vel = cond_v

                # Conditioned runs: replace velocity on conditioned frames with GT velocity.
                if is_cond and cond_ind is not None:
                    ind_4d = cond_ind[0].to(torch.float32)
                    vel = ind_4d * (init_noise - cond_lat[0].to(torch.float32)) + (1 - ind_4d) * vel.to(torch.float32)

                lat_4d = self.scheduler.step(vel.unsqueeze(0), t, lat_4d.unsqueeze(0), **step_kw,
                                             return_dict=False)[0].squeeze(0)
                pbar.update()

        batch.latents = lat_4d.to(target_dtype).unsqueeze(0)
        return batch


class Cosmos25T2WDenoisingStage(Cosmos25DenoisingStage):
    _CONDITIONING_FIELDS = ("conditioning_latents", "cond_indicator", "uncond_indicator")

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        for attr in self._CONDITIONING_FIELDS:
            if hasattr(batch, attr):
                setattr(batch, attr, None)
        return super().forward(batch, fastvideo_args)


class Cosmos25DistilledT2WDenoisingStage(Cosmos25DenoisingStage):
    """Four-step TrigFlow/x0 denoising for the released distilled student."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _ensure_transformer(self, fastvideo_args)
        latents = batch.latents
        if latents is None:
            raise ValueError("latents must be provided for Cosmos25DistilledT2WDenoisingStage")
        if not batch.prompt_embeds:
            raise ValueError("prompt_embeds must be provided for Cosmos25 distilled inference")

        timesteps = _resolve_timesteps(self.scheduler, batch, latents.device)
        target_dtype = _infer_model_dtype(self.transformer)
        autocast_on = (latents.device.type == "cuda" and target_dtype != torch.float32
                       and not fastvideo_args.disable_autocast)
        bsz, _, lat_t, lat_h, lat_w = latents.shape
        cond_mask = torch.zeros((bsz, 1, lat_t, lat_h, lat_w), device=latents.device, dtype=target_dtype)
        pad_mask = torch.ones((bsz, 1, lat_h, lat_w), device=latents.device, dtype=target_dtype)
        fps_t = _resolve_batch_fps(batch.fps, latents.device, target_dtype)

        state = latents.to(torch.float64)
        with self.progress_bar(total=len(timesteps)) as pbar:
            for t_val in timesteps:
                # Truncate the evolving FP64 state to FP32 only for the network
                # input; the x0 reconstruction and the fixed-noise update run in
                # FP64, as in the official driver transcribed in
                # test_cosmos25_distilled_scheduler_parity.py.
                model_in = self.scheduler.scale_model_input(state, t_val).float()
                model_ts = torch.full((bsz, lat_t), float(t_val), device=latents.device, dtype=target_dtype)
                with (
                        set_forward_context(current_timestep=int(round(float(t_val) * 1000)),
                                            attn_metadata=None,
                                            forward_batch=batch),
                        torch.autocast(device_type=latents.device.type, dtype=target_dtype, enabled=autocast_on),
                ):
                    pred = _unwrap_output(
                        _call_cosmos25_dit(
                            self.transformer,
                            model_in.to(target_dtype),
                            batch.prompt_embeds[0].to(target_dtype),
                            model_ts,
                            fps_t,
                            cond_mask,
                            pad_mask,
                        ))
                if pred.shape != state.shape:
                    raise ValueError(f"Cosmos25 distilled DiT returned shape {pred.shape}; expected {state.shape}")
                state = self.scheduler.step(pred.float(), t_val, state, generator=batch.generator, return_dict=False)[0]
                pbar.update()

        # The official implementation returns a finite FP32 x0 for VAE decode.
        final = state.float()
        _assert_finite_rollout(final, "Cosmos25 distilled rollout")
        batch.latents = final
        return batch


class Cosmos25DFDV2WDenoisingStage(Cosmos25DenoisingStage):
    """Four-step DFD ODE rollout with clean first-frame preservation."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _ensure_transformer(self, fastvideo_args)
        state = batch.latents
        cond_lat, cond_mask = getattr(batch, "conditioning_latents", None), getattr(batch, "cond_mask", None)
        if state is None:
            raise ValueError("latents must be provided for Cosmos25DFDV2WDenoisingStage")
        if cond_lat is None or cond_mask is None:
            raise ValueError("DFD V2W requires conditioning_latents and cond_mask")
        if not batch.prompt_embeds:
            raise ValueError("prompt_embeds must be provided for Cosmos25 DFD inference")

        timesteps = _resolve_timesteps(self.scheduler, batch, state.device)
        target_dtype = _infer_model_dtype(self.transformer)
        autocast_on = (state.device.type == "cuda" and target_dtype != torch.float32
                       and not fastvideo_args.disable_autocast)
        bsz, ch, lat_t, lat_h, lat_w = state.shape
        cond_mask = cond_mask.to(device=state.device, dtype=target_dtype)
        mask_ch = cond_mask.expand(-1, ch, -1, -1, -1)
        cond_full = torch.zeros_like(state)
        cond_full[:, :, :cond_lat.shape[2]] = cond_lat.to(state)

        raw_pm = getattr(batch, "padding_mask", None)
        pad_mask = (raw_pm.to(device=state.device, dtype=target_dtype)
                    if isinstance(raw_pm, torch.Tensor) else state.new_zeros(bsz, 1, lat_h, lat_w))
        fps_t = _resolve_batch_fps(batch.fps, state.device, torch.float32)

        state = state.to(target_dtype)
        cond_t_bool = cond_mask[:, 0, :, 0, 0].bool()
        with self.progress_bar(total=len(timesteps)) as pbar:
            for t_val in timesteps:
                model_in = cond_full * mask_ch + state * (1 - mask_ch)
                model_ts = t_val.expand(bsz, lat_t).clone()
                model_ts[cond_t_bool] = 0
                with (
                        set_forward_context(current_timestep=int(round(float(t_val) * 1000)),
                                            attn_metadata=None,
                                            forward_batch=batch),
                        torch.autocast(device_type=state.device.type, dtype=target_dtype, enabled=autocast_on),
                ):
                    pred = _unwrap_output(
                        _call_cosmos25_dit(
                            self.transformer,
                            model_in,
                            batch.prompt_embeds[0].to(target_dtype),
                            model_ts,
                            fps_t,
                            cond_mask,
                            pad_mask,
                        ))
                step_out = self.scheduler.step(pred, t_val, state, generator=batch.generator, return_dict=True)
                prediction = cond_full * mask_ch + step_out.pred_original_sample * (1 - mask_ch)
                state = cond_full * mask_ch + step_out.prev_sample * (1 - mask_ch)
                pbar.update()

        prediction = prediction.to(target_dtype)
        _assert_finite_rollout(prediction, "Cosmos25 DFD rollout")
        batch.latents = prediction
        return batch


class Cosmos25V2WDenoisingStage(Cosmos25DenoisingStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        return super().forward(batch, fastvideo_args)


class Cosmos25AutoDenoisingStage(PipelineStage):
    performance_component_metric = "dit_time_s"

    def __init__(self, transformer, scheduler) -> None:
        super().__init__()
        self._t2w = Cosmos25T2WDenoisingStage(transformer=transformer, scheduler=scheduler)
        self._v2w = Cosmos25V2WDenoisingStage(transformer=transformer, scheduler=scheduler)

    def pipeline(self):
        return self._v2w.pipeline() if self._v2w.pipeline else None

    def _delegate(self, batch: ForwardBatch):
        return self._v2w if getattr(batch, "conditioning_latents", None) is not None else self._t2w

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        return self._delegate(batch).forward(batch, fastvideo_args)

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return self._delegate(batch).verify_input(batch, fastvideo_args)

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return self._delegate(batch).verify_output(batch, fastvideo_args)


def __getattr__(name: str) -> Any:
    # Keep legacy imports without an eager family -> shared -> family cycle.
    if name == "DmdDenoisingStage":
        from fastvideo.pipelines.basic.wan.stages.dmd import DmdDenoisingStage

        return DmdDenoisingStage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
