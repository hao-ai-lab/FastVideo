# SPDX-License-Identifier: Apache-2.0
"""LTX-2 model plugin (per-role instance).

Subclasses WanModel but replaces the pieces where LTX-2 differs:
  - blocks are nested under ``transformer.model``, so activation checkpointing must target the inner module
  - the LTX-2 VAE's ``encode`` already normalizes latents, so there is no ``normalize_dit_input`` call
  - sigma sampling follows the official LTX-2 trainer: stretched shifted-logit-normal with a token-count-dependent
    shift (0.95 @ 1024 tokens -> 2.05 @ 4096 tokens) and a 10% uniform mixture, instead of scheduler-index sampling
  - the DiT consumes PER-TOKEN sigmas in [0, 1] shaped [B, tokens] (not integer 0-1000 timesteps) and returns the
    DENOISED x0 prediction; ``predict_noise`` converts it back to the framework's velocity convention
    v = (x_t - x0) / sigma so the default FineTune target ``noise - clean`` applies unchanged
  - temporal RoPE coordinates are divided by fps read from ``get_forward_context().forward_batch.fps``; training must
    set it to the data fps or validation (which uses the preset fps) would see different temporal frequencies
  - the ~5.8B audio / cross-modal (a2v, v2a, av_ca) parameters are frozen: video-only forwards never give them
    gradients, and freezing keeps them out of DCP checkpoints and optimizer state
"""

from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING

import torch

import fastvideo.envs as envs
from fastvideo.train.utils.negative_prompt import encode_negative_prompt
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.models.dits.ltx2 import VideoLatentShape
from fastvideo.pipelines import ForwardBatch, TrainingBatch
from fastvideo.platforms import AttentionBackendEnum

from fastvideo.train.models.wan.wan import WanModel
from fastvideo.train.utils.activation_checkpoint import apply_activation_checkpointing
from fastvideo.train.utils.module_state import apply_trainable
from fastvideo.train.utils.moduleloader import load_module_from_path

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import TrainingConfig
    from fastvideo.train.utils.lora import LoraConfig

logger = init_logger(__name__)

# Name substrings of the audio branch and the audio<->video cross-modal
# machinery, which get no gradients in video-only forwards.
_AUDIO_PARAM_PATTERNS = ("audio", "a2v", "v2a", "av_ca")

# Official LTX-2 trainer timestep sampler constants
# (ltx_trainer/timestep_samplers.py: ShiftedLogitNormalTimestepSampler).
_SIGMA_MIN_TOKENS = 1024.0
_SIGMA_MAX_TOKENS = 4096.0
_SIGMA_MIN_SHIFT = 0.95
_SIGMA_MAX_SHIFT = 2.05
_SIGMA_STD = 1.0
_SIGMA_EPS = 1e-3
# 0.5% / 99.9% normal percentiles used to stretch the logit-normal
# samples so the sigma distribution covers the full [0, 1] range.
_SIGMA_Z_LO = -2.5758
_SIGMA_Z_HI = 3.0902

# Preset fps for LTX-2 checkpoints; used when a batch carries no fps
# metadata so training RoPE still matches validation inference.
_DEFAULT_ROPE_FPS = 24.0

LTX2_UNCONDITIONAL_PROMPT = ""


def _resolve_unconditional_prompt(model_path: str) -> str:
    """The prompt LTX-2 inference feeds its CFG unconditional branch: the checkpoint preset's ``negative_prompt``.

    It is empty for the distilled presets and the long quality-negative prompt for the base presets that run CFG. A
    *model_path* without a preset gets ``SamplingParam``'s default, which is also the sampler's fallback.
    """
    from fastvideo.api.sampling_param import SamplingParam

    return SamplingParam.from_pretrained(model_path).negative_prompt or LTX2_UNCONDITIONAL_PROMPT


class LTX2Model(WanModel):
    """LTX-2 per-role model for the modular trainer."""

    _transformer_cls_name: str = "LTX2Transformer3DModel"

    def __init__(self,
                 *,
                 init_from: str,
                 training_config: TrainingConfig,
                 trainable: bool = True,
                 disable_custom_init_weights: bool = False,
                 enable_gradient_checkpointing_type: str | None = None,
                 transformer_override_safetensor: str | None = None,
                 lora: LoraConfig | dict[str, Any] | None = None,
                 attention_backend: AttentionBackendEnum | str | None = None,
                 train_audio: bool = False,
                 timestep_uniform_prob: float = 0.1) -> None:
        if train_audio:
            raise NotImplementedError("LTX2Model only supports video-only training; "
                                      "train_audio=True requires audio batch, forward, "
                                      "and loss plumbing.")

        self._training_cfg_rate = float(getattr(training_config.data, "training_cfg_rate", 0.0) or 0.0)
        self._timestep_uniform_prob = float(timestep_uniform_prob)
        self._rope_fps: float = _DEFAULT_ROPE_FPS
        self._rope_forward_batch: ForwardBatch | None = None

        # The LTX-2 sigma sampler below does not use the scheduler; keep it
        # unshifted for the inherited add_noise / num_train_timesteps.
        super().__init__(init_from=init_from,
                         training_config=training_config,
                         trainable=trainable,
                         disable_custom_init_weights=disable_custom_init_weights,
                         flow_shift=1.0,
                         enable_gradient_checkpointing_type=enable_gradient_checkpointing_type,
                         transformer_override_safetensor=transformer_override_safetensor,
                         lora=lora,
                         attention_backend=attention_backend)
        if trainable:
            self._freeze_audio_parameters()

        # Gemma is ~23GB per rank, so only pay for the unconditional
        # embedding when CFG dropout is actually enabled.
        self.set_requires_negative_conditioning(self._training_cfg_rate > 0.0)

    def _load_transformer(self,
                          *,
                          init_from: str,
                          trainable: bool,
                          disable_custom_init_weights: bool,
                          enable_gradient_checkpointing_type: str | None,
                          training_config: TrainingConfig,
                          transformer_override_safetensor: str | None = None,
                          attention_backend: AttentionBackendEnum | str | None = None) -> torch.nn.Module:
        transformer = load_module_from_path(model_path=init_from,
                                            module_type="transformer",
                                            training_config=training_config,
                                            disable_custom_init_weights=disable_custom_init_weights,
                                            override_transformer_cls_name=self._transformer_cls_name,
                                            transformer_override_safetensor=transformer_override_safetensor,
                                            attention_backend=attention_backend)
        if trainable and enable_gradient_checkpointing_type:
            # LTX-2 nests transformer_blocks under ``.model``; applying
            # checkpointing at the wrapper level raises because no block
            # list is found there.
            transformer.model = apply_activation_checkpointing(transformer.model,
                                                               checkpointing_type=enable_gradient_checkpointing_type)
        if self._enable_lora_if_configured(transformer):
            return transformer
        return apply_trainable(transformer, trainable=trainable)

    def _freeze_audio_parameters(self) -> None:
        frozen_params = 0
        for name, param in self.transformer.named_parameters():
            if any(pattern in name for pattern in _AUDIO_PARAM_PATTERNS):
                param.requires_grad_(False)
                frozen_params += param.numel()
        logger.info("LTX2Model: froze %.2fB audio/cross-modal parameters (video-only training)", frozen_params / 1e9)

    def _dataloader_cfg_rate(self) -> float | None:
        # ``_apply_cfg_dropout`` performs the CFG drop by swapping in the cached
        # unconditional embedding. The shared parquet collate's zeroing drop
        # must stay off: stacking both would leave an independent ~p*(1-p) of
        # rows training against an all-zero text embedding.
        return 0.0

    def ensure_negative_conditioning(self) -> None:
        """Cache the unconditional conditioning used by CFG dropout.

        Dropped samples must carry the embedding inference uses for its unconditional branch (the preset's
        ``negative_prompt`` through Gemma + the Embeddings1D connector) rather than zeros.
        ``LTX2GemmaTextEncoderModel`` owns the connector, so ``encode_negative_prompt`` already produces the
        post-connector tensor.
        """
        if self.negative_prompt_embeds is not None:  # type: ignore[has-type]
            return

        assert self.training_config is not None
        self.negative_prompt_embeds, self.negative_prompt_attention_mask = encode_negative_prompt(
            self.training_config,
            prompt=_resolve_unconditional_prompt(self.training_config.model_path),
            device=self.device,
            dtype=self._get_training_dtype(),
        )

    @torch.no_grad()
    def decode_latents(self, latents_b_t_c_h_w: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            raise RuntimeError("LTX-2 VAE is not initialized")
        latents = latents_b_t_c_h_w.permute(0, 2, 1, 3, 4)
        # The LTX-2 decoder un-normalizes internally via its
        # per-channel statistics buffers; no external denorm.
        media = self.vae.decode(latents.to(next(self.vae.parameters()).dtype))
        return (media.float() / 2 + 0.5).clamp(0, 1)

    def _init_timestep_mechanics(self) -> None:
        assert self.training_config is not None
        # LTX2T2VConfig carries no flow_shift (sigmas are computed
        # inline by the pipeline); the inherited shift/clamp helpers
        # are unused for fine-tuning, so default to identity shift.
        flow_shift = self.training_config.pipeline_config.flow_shift  # type: ignore[union-attr]
        self.timestep_shift = float(flow_shift) if flow_shift is not None else 1.0
        self.num_train_timestep = int(self.noise_scheduler.num_train_timesteps)
        self.min_timestep = 0
        self.max_timestep = self.num_train_timestep

    def _apply_cfg_dropout(self, encoder_hidden_states: torch.Tensor, encoder_attention_mask: torch.Tensor, *,
                           generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace a fraction of the batch with the unconditional embedding.

        The shared parquet path zeroes the stored embedding instead, which for LTX-2 would train an unconditional
        branch the sampler never sees.
        """
        if self._training_cfg_rate <= 0.0:
            return encoder_hidden_states, encoder_attention_mask

        self.ensure_negative_conditioning()
        neg_embeds, neg_mask = self.negative_prompt_embeds, self.negative_prompt_attention_mask
        if neg_embeds is None or neg_mask is None:
            raise RuntimeError("ensure_negative_conditioning() did not populate the LTX-2 unconditional embedding")

        keep = torch.rand(encoder_hidden_states.shape[0], generator=generator, device=generator.device)
        drop = (keep < self._training_cfg_rate).to(encoder_hidden_states.device)
        if not bool(drop.any()):
            return encoder_hidden_states, encoder_attention_mask

        embeds, mask = encoder_hidden_states.clone(), encoder_attention_mask.clone()
        neg_embeds = neg_embeds.to(device=embeds.device, dtype=embeds.dtype)
        neg_mask = neg_mask.to(device=mask.device, dtype=mask.dtype)
        if neg_embeds.shape[1] != embeds.shape[1] or neg_mask.shape[1] != mask.shape[1]:
            raise ValueError("LTX-2 unconditional embedding length does not match the batch "
                             f"text length: unconditional {tuple(neg_embeds.shape)} / "
                             f"{tuple(neg_mask.shape)} vs batch {tuple(embeds.shape)} / "
                             f"{tuple(mask.shape)}. The dataset was likely preprocessed with a "
                             "different text_len than the checkpoint config used for training.")
        for idx in torch.nonzero(drop, as_tuple=False).flatten().tolist():
            embeds[idx] = neg_embeds[0]
            mask[idx] = neg_mask[0]
        return embeds, mask

    def prepare_batch(self,
                      raw_batch: dict[str, Any],
                      *,
                      generator: torch.Generator,
                      latents_source: Literal["data", "zeros"] = "data") -> TrainingBatch:
        assert self.training_config is not None
        tc = self.training_config
        dtype, device = self._get_training_dtype(), self.device
        embeds, mask = raw_batch["text_embedding"], raw_batch["text_attention_mask"]

        if latents_source == "zeros":
            vae_config = tc.pipeline_config.vae_config.arch_config  # type: ignore[union-attr]
            num_channels = getattr(vae_config, "z_dim", getattr(vae_config, "latent_channels", 128))
            ratio = vae_config.spatial_compression_ratio
            latents = torch.zeros(embeds.shape[0],
                                  num_channels,
                                  tc.data.num_latent_t,
                                  tc.data.num_height // ratio,
                                  tc.data.num_width // ratio,
                                  device=device,
                                  dtype=dtype)
        elif latents_source == "data":
            if "vae_latent" not in raw_batch:
                raise ValueError("vae_latent not found in batch and latents_source='data'")
            latents = raw_batch["vae_latent"][:, :, :tc.data.num_latent_t].to(device, dtype=dtype)
        else:
            raise ValueError(f"Unknown latents_source: {latents_source!r}")

        self._check_text_embedding_dim(embeds)
        embeds, mask = self._apply_cfg_dropout(embeds, mask, generator=generator)

        training_batch = TrainingBatch()
        training_batch.latents = latents
        training_batch.encoder_hidden_states = embeds.to(device, dtype=dtype)
        training_batch.encoder_attention_mask = mask.to(device, dtype=dtype)
        training_batch.infos = raw_batch.get("info_list")
        self._update_rope_fps(training_batch.infos)
        training_batch = self._prepare_dit_inputs(training_batch, generator)
        training_batch = self._build_attention_metadata(training_batch)
        training_batch.attn_metadata_vsa = None
        return training_batch

    def predict_noise(self,
                      noisy_latents: torch.Tensor,
                      timestep: torch.Tensor,
                      batch: TrainingBatch,
                      *,
                      conditional: bool,
                      cfg_uncond: dict[str, Any] | None = None,
                      attn_kind: Literal["dense", "vsa"] = "dense",
                      clean_x: torch.Tensor | None = None,
                      aug_t: torch.Tensor | None = None) -> torch.Tensor:
        if clean_x is not None or aug_t is not None:
            raise NotImplementedError("LTX2Model does not support teacher forcing inputs")
        dtype = self._get_training_dtype()
        text_dict = batch.conditional_dict if conditional else self._get_uncond_text_dict(batch, cfg_uncond=cfg_uncond)
        if conditional and text_dict is None:
            raise RuntimeError("Missing conditional_dict in TrainingBatch")
        if attn_kind not in ("dense", "vsa"):
            raise ValueError(f"Unknown attn_kind: {attn_kind!r}")

        assert batch.sigmas is not None
        # finetune.py hands noisy_latents in (B, T, C, H, W); the LTX-2
        # DiT expects (B, C, T, H, W).
        noisy_bcthw = noisy_latents.permute(0, 2, 1, 3, 4).to(dtype)
        with torch.autocast(self.device.type, dtype=dtype), set_forward_context(
                current_timestep=batch.timesteps,
                attn_metadata=batch.attn_metadata,
                forward_batch=self._make_rope_forward_batch(),
        ):
            input_kwargs = self._build_distill_input_kwargs(noisy_bcthw, timestep, text_dict)
            denoised = self._get_transformer(timestep)(**input_kwargs)
        if isinstance(denoised, tuple):
            denoised = denoised[0]

        # Convert the denoised x0 prediction (sample - velocity * sigma) back
        # to velocity in fp32: sigma can be ~1e-3 and bf16 division would
        # amplify quantization error.
        velocity = (noisy_bcthw.float() - denoised.float()) / batch.sigmas.float()
        return velocity.permute(0, 2, 1, 3, 4)

    def backward(self, loss: torch.Tensor, ctx: Any, *, grad_accum_rounds: int) -> None:
        timesteps, attn_metadata = ctx
        # Re-enter the forward context with the same fps-carrying batch
        # so activation-checkpoint recompute sees identical RoPE inputs.
        with set_forward_context(current_timestep=timesteps,
                                 attn_metadata=attn_metadata,
                                 forward_batch=self._make_rope_forward_batch()):
            (loss / max(1, int(grad_accum_rounds))).backward()

    def _check_text_embedding_dim(self, encoder_hidden_states: torch.Tensor) -> None:
        """Fail fast when the parquet was preprocessed with a mismatched
        text stack (LTX-2.0 stores 3840-d post-connector embeddings; 2.3
        has no in-DiT caption projection and expects 4096-d)."""
        # Read the LOADED transformer's config: the transformer loader
        # deepcopies pipeline_config.dit_config before applying the
        # checkpoint's arch flags, so training_config.pipeline_config
        # never sees version flags like caption_proj_before_connector.
        arch = self.transformer.config.arch_config
        before_connector = bool(getattr(arch, "caption_proj_before_connector", False))
        expected_dim = int(arch.cross_attention_dim if before_connector else arch.caption_channels)
        actual_dim = int(encoder_hidden_states.shape[-1])
        if actual_dim != expected_dim:
            raise ValueError(f"text_embedding width {actual_dim} does not match the "
                             f"checkpoint's expected text context dim {expected_dim}. "
                             "The parquet was likely preprocessed with a different "
                             "LTX-2 version (2.0 stores 3840-d, 2.3 stores 4096-d); "
                             "re-run preprocess_ltx2_overfit.py with FASTVIDEO_TEST_LTX2_OVERFIT_MODEL "
                             "set to the same checkpoint as models.student.init_from.")

    def _update_rope_fps(self, infos: list[dict[str, Any]] | None) -> None:
        fps = float((infos[0].get("fps") if infos else None) or 0.0)
        if fps <= 0:
            fps = _DEFAULT_ROPE_FPS
        if self._rope_forward_batch is None or fps != self._rope_fps:
            self._rope_fps = fps
            self._rope_forward_batch = ForwardBatch(data_type="video", fps=fps)

    def _make_rope_forward_batch(self) -> ForwardBatch:
        if self._rope_forward_batch is None:
            self._rope_forward_batch = ForwardBatch(data_type="video", fps=self._rope_fps)
        return self._rope_forward_batch

    def _sample_ltx2_sigmas(self, batch_size: int, token_count: int, device: torch.device,
                            generator: torch.Generator) -> torch.Tensor:
        """Official LTX-2 stretched shifted-logit-normal sigma sampler.

        mu is linearly interpolated from the patchified video token count (unclamped, matching the official trainer),
        the logit-normal samples are stretched to cover [0, 1] using the 0.5%/99.9% percentiles, and 10% of samples
        are replaced by U(eps, 1).
        """
        slope = (_SIGMA_MAX_SHIFT - _SIGMA_MIN_SHIFT) / (_SIGMA_MAX_TOKENS - _SIGMA_MIN_TOKENS)
        mu = slope * float(token_count) + (_SIGMA_MIN_SHIFT - slope * _SIGMA_MIN_TOKENS)

        normal = torch.randn((batch_size, ), generator=generator, device=device, dtype=torch.float32) * _SIGMA_STD + mu
        lo = torch.sigmoid(torch.tensor(mu + _SIGMA_Z_LO * _SIGMA_STD, device=device))
        hi = torch.sigmoid(torch.tensor(mu + _SIGMA_Z_HI * _SIGMA_STD, device=device))
        raw = (torch.sigmoid(normal) - lo) / (hi - lo)
        stretched = torch.where(raw >= _SIGMA_EPS, raw, 2 * _SIGMA_EPS - raw).clamp(0.0, 1.0)

        if self._timestep_uniform_prob > 0.0:
            prob = torch.rand((batch_size, ), generator=generator, device=device)
            uniform = torch.rand((batch_size, ), generator=generator, device=device) * (1.0 - _SIGMA_EPS) + _SIGMA_EPS
            stretched = torch.where(prob > self._timestep_uniform_prob, stretched, uniform)
        return stretched

    def _prepare_dit_inputs(self, training_batch: TrainingBatch, generator: torch.Generator) -> TrainingBatch:
        assert self.training_config is not None
        latents = training_batch.latents
        assert isinstance(latents, torch.Tensor)

        video_shape = VideoLatentShape.from_torch_shape(latents.shape)
        patchifier = getattr(self.transformer, "patchifier", None)
        if patchifier is not None:
            self._token_count = int(patchifier.get_token_count(video_shape))
        else:
            self._token_count = int(latents.shape[2] * latents.shape[3] * latents.shape[4])

        sigmas = self._sample_ltx2_sigmas(latents.shape[0], self._token_count, latents.device, generator)
        if int(self.training_config.distributed.sp_size or 1) > 1:
            self.sp_group.broadcast(sigmas, src=0)

        noise = torch.randn(latents.shape, generator=generator, device=latents.device, dtype=latents.dtype)
        sigmas_expanded = sigmas.view(-1, 1, 1, 1, 1)
        noisy = (1.0 - sigmas_expanded) * latents.float() + sigmas_expanded * noise.float()
        training_batch.noisy_model_input = noisy.to(latents.dtype)
        # Keep the framework-wide "timesteps ~ sigma * 1000" convention
        # (used for logging and the forward context); sigmas stay fp32
        # for the velocity conversion.
        training_batch.timesteps = sigmas * 1000.0
        training_batch.sigmas = sigmas_expanded
        training_batch.noise = noise
        training_batch.raw_latent_shape = latents.shape
        training_batch.conditional_dict = {
            "encoder_hidden_states": training_batch.encoder_hidden_states,
            "encoder_attention_mask": training_batch.encoder_attention_mask,
        }
        training_batch.latents = latents.permute(0, 2, 1, 3, 4)
        return training_batch

    def _build_attention_metadata(self, training_batch: TrainingBatch) -> TrainingBatch:
        if envs.FASTVIDEO_ATTENTION_BACKEND.get() in ("VIDEO_SPARSE_ATTN", "VMOBA_ATTN"):
            raise NotImplementedError("LTX2Model does not support VSA/VMOBA attention backends")
        training_batch.attn_metadata = None
        return training_batch

    def _build_distill_input_kwargs(
        self,
        noise_input: torch.Tensor,
        timestep: torch.Tensor,
        text_dict: dict[str, torch.Tensor] | None,
        clean_x: torch.Tensor | None = None,
        aug_t: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if text_dict is None:
            raise ValueError("text_dict cannot be None for LTX-2 forward")
        if clean_x is not None or aug_t is not None:
            raise NotImplementedError("LTX2Model does not support teacher forcing inputs")

        # noise_input arrives already in (B, C, T, H, W).
        batch_size = noise_input.shape[0]
        token_count = getattr(self, "_token_count", None)
        if token_count is None:
            token_count = int(noise_input.shape[2] * noise_input.shape[3] * noise_input.shape[4])

        # Per-token sigmas in [0, 1], the same everywhere for plain T2V (i2v-style
        # conditioning would zero conditioned tokens); ``timestep`` is sigma*1000.
        sigma = (timestep.to(torch.float32) / 1000.0).view(batch_size, 1)
        return {
            "hidden_states": noise_input,
            "encoder_hidden_states": text_dict["encoder_hidden_states"],
            # Post-connector embeddings are all-valid; the connector
            # replaced pad positions with learnable registers.
            "encoder_attention_mask": None,
            "timestep": sigma.expand(batch_size, token_count).contiguous(),
            "return_dict": False,
        }
