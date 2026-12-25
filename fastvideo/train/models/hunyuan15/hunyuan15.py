# SPDX-License-Identifier: Apache-2.0
"""HunyuanVideo 1.5 model plugin (per-role instance).

Subclasses WanModel since HunyuanVideo 1.5 uses the same FlowMatchEulerDiscreteScheduler and linear-interpolation
noise schedule. Differences: latents scaled by a single VAE scaling_factor, dual text streams
(``encoder_hidden_states`` is ``[qwen, byt5]``) without a mask, hidden_states in (B, C, T, H, W), an all-zero
``encoder_hidden_states_image`` selecting the T2V branch, and flow_shift = 5.0 (480p T2V).
"""

from __future__ import annotations

from typing import Any, Literal, TYPE_CHECKING

import os
import copy
import torch

from fastvideo.train.models.wan.wan import WanModel
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.pipelines import TrainingBatch
from fastvideo.training.training_utils import normalize_dit_input

logger = init_logger(__name__)

if TYPE_CHECKING:
    from fastvideo.train.utils.lora import LoraConfig
    from fastvideo.train.utils.training_config import TrainingConfig


class Hunyuan15Model(WanModel):
    """HunyuanVideo 1.5 per-role model; everything not overridden here is WanModel's behaviour."""

    _transformer_cls_name: str = "HunyuanVideo15Transformer3DModel"

    def __init__(self,
                 *,
                 init_from: str,
                 training_config: TrainingConfig,
                 trainable: bool = True,
                 disable_custom_init_weights: bool = False,
                 flow_shift: float = 5.0,
                 enable_gradient_checkpointing_type: str | None = None,
                 transformer_override_safetensor: str | None = None,
                 lora: LoraConfig | dict[str, Any] | None = None) -> None:
        super().__init__(init_from=init_from,
                         training_config=training_config,
                         trainable=trainable,
                         disable_custom_init_weights=disable_custom_init_weights,
                         flow_shift=flow_shift,
                         enable_gradient_checkpointing_type=enable_gradient_checkpointing_type,
                         transformer_override_safetensor=transformer_override_safetensor,
                         lora=lora)
        self.negative_prompt_embeds_2: torch.Tensor | None = None
        # Warn once per model: the condition is a property of the dataset, so repeating it would bury the log line.
        self._warned_missing_byt5 = False
        # FineTuneMethod hard-codes conditional=True, so encoding the negative prompt would load the ~16GB Qwen
        # encoder on every rank for an embedding nothing reads. DMD2 re-enables this from its own __init__ when its
        # cfg_uncond policy needs negative prompts.
        self.set_requires_negative_conditioning(False)

    def init_preprocessors(self, training_config: TrainingConfig) -> None:
        """Fix the dataloader text padding length before the base class builds the dataloader.

        Qwen2_5_VLArchConfig leaves ``text_len`` at 0, which would pad text to zero tokens. The real padded length is
        the Qwen tokenizer max length minus the cropped template tokens (1108 - 108 = 1000), matching the preprocess
        output.
        """
        pipeline_config = training_config.pipeline_config
        assert pipeline_config is not None
        pipeline_config.text_encoder_configs[0].arch_config.text_len = int(pipeline_config.text_encoder_max_lengths[0] -
                                                                           pipeline_config.text_encoder_crop_start)
        super().init_preprocessors(training_config)

    def _t2v_parquet_schema(self) -> Any:
        """HY1.5 rows carry a ByT5 triplet next to the Qwen one.

        The collator only emits the tensor fields its schema names, so the base schema would drop the glyph stream
        before ``prepare_batch`` ever sees it.
        """
        from fastvideo.dataset.dataloader.schema import pyarrow_schema_t2v_dual_text
        return pyarrow_schema_t2v_dual_text

    @torch.no_grad()
    def decode_latents(self, latents_b_t_c_h_w: torch.Tensor) -> torch.Tensor:
        """Decode to pixels; this VAE has one scaling factor instead of Wan's per-channel mean and std."""
        if self.vae is None:
            raise RuntimeError("HunyuanVideo 1.5 VAE is not initialized")
        latents = latents_b_t_c_h_w.permute(0, 2, 1, 3, 4).float()
        if not bool(getattr(self.vae, "handles_latent_denorm", False)):
            latents = latents / self.vae.scaling_factor
        # The 480p config builds the VAE under fp16 (vae_precision="fp16"),
        # so hand the decoder its own parameter dtype instead of fp32.
        vae_dtype = next(self.vae.parameters()).dtype
        media = self.vae.to(latents.device).decode(latents.to(vae_dtype))
        return (media / 2 + 0.5).clamp(0, 1)

    def _arch_config(self) -> Any:
        """The DiT arch config that constrains this model's tensors."""
        assert self.training_config is not None
        return self.training_config.pipeline_config.dit_config.arch_config  # type: ignore[union-attr]

    def _byt5_embed_dim(self) -> int:
        """Width of the ByT5 stream: ``text_embed_2_dim`` builds the DiT ``nn.LayerNorm`` this tensor has to satisfy.

        The encoder-side ``T5ArchConfig`` default of 512 is unrelated to it.
        """
        return int(self._arch_config().text_embed_2_dim)

    def prepare_batch(self,
                      raw_batch: dict[str, Any],
                      *,
                      generator: torch.Generator,
                      latents_source: Literal["data", "zeros"] = "data") -> TrainingBatch:
        """Same flow as Wan, with dual text embeddings (Qwen + ByT5), trim-to-longest padding removal and
        "hunyuan15" VAE scaling."""
        if self._requires_negative_conditioning:
            self.ensure_negative_conditioning()
        assert self.training_config is not None
        tc = self.training_config
        dtype, device = self._get_training_dtype(), self.device
        embeds, mask = raw_batch["text_embedding"], raw_batch["text_attention_mask"]
        batch_size = embeds.shape[0]

        embeds_2, mask_2 = raw_batch.get("text_embedding_2"), raw_batch.get("text_attention_mask_2")
        if embeds_2 is None or mask_2 is None:
            # Legacy parquet, or a dataset schema that lacks the ByT5 columns: use a zero-token embedding, matching
            # the inference empty-ByT5 convention. Say so, because a run conditioned on nothing otherwise looks
            # exactly like a run that works (finite grads, falling loss, full speed).
            if not self._warned_missing_byt5:
                self._warned_missing_byt5 = True
                logger.warning(
                    "No ByT5 embeddings in this batch (text_embedding_2=%s, "
                    "text_attention_mask_2=%s); training with glyph "
                    "conditioning DISABLED. Expected for data preprocessed "
                    "without the secondary text encoder; if you did "
                    "preprocess it, check that the dataset schema declares "
                    "the text_embedding_2 columns.", "missing" if embeds_2 is None else "present",
                    "missing" if mask_2 is None else "present")
            embeds_2 = torch.zeros(batch_size, 0, self._byt5_embed_dim(), dtype=embeds.dtype)
            mask_2 = torch.zeros(batch_size, 0, dtype=mask.dtype)

        # Trim padding to the longest valid length in the batch: the HY1.5 DiT has no text-mask input, so leftover
        # padding would dilute the token refiner's mean-pool. With B=1 this equals inference's exact-length behaviour.
        prompt_lengths = mask.sum(dim=1)
        max_len, min_len = int(prompt_lengths.max().item()), int(prompt_lengths.min().item())
        if min_len != max_len:
            logger.warning(
                "Batch mixes prompt lengths (%s..%s tokens). HY1.5's DiT takes "
                "no text mask and mean-pools every token it is given, so the "
                "shorter prompts keep padding and their conditioning depends "
                "on the longest prompt in the batch. Use train_batch_size=1 "
                "or bucket samples by prompt length.", min_len, max_len)
        embeds_2 = embeds_2[:, :int(mask_2.sum(dim=1).max().item())]

        if latents_source == "zeros":
            vae_config = tc.pipeline_config.vae_config.arch_config  # type: ignore[union-attr]
            ratio = vae_config.spatial_compression_ratio
            latents = torch.zeros(batch_size,
                                  getattr(vae_config, "latent_channels", 32),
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

        training_batch = TrainingBatch()
        training_batch.encoder_hidden_states = embeds[:, :max_len].to(device, dtype=dtype)
        training_batch.encoder_attention_mask = mask[:, :max_len].to(device, dtype=dtype)
        training_batch.infos = raw_batch.get("info_list")
        # Parquet stores raw latent_dist.mode() outputs; this multiplies by the VAE scaling factor (1.03682).
        training_batch.latents = normalize_dit_input("hunyuan15", latents, self.vae)
        training_batch = self._prepare_dit_inputs(training_batch, generator)

        # The base class only knows the primary text stream; attach the
        # ByT5 stream to the dicts consumed by _build_distill_input_kwargs.
        assert training_batch.conditional_dict is not None
        training_batch.conditional_dict["encoder_hidden_states_2"] = embeds_2.to(device, dtype=dtype)
        if training_batch.unconditional_dict is not None and self.negative_prompt_embeds_2 is not None:
            neg_embeds_2 = self.negative_prompt_embeds_2
            if neg_embeds_2.shape[0] == 1 and batch_size > 1:
                neg_embeds_2 = neg_embeds_2.expand(batch_size, *neg_embeds_2.shape[1:]).contiguous()
            training_batch.unconditional_dict["encoder_hidden_states_2"] = neg_embeds_2

        training_batch = self._build_attention_metadata(training_batch)
        # Shallow copy: both views share the lru_cache'd index tensors and differ only in the float ``VSA_sparsity``.
        training_batch.attn_metadata_vsa = copy.copy(training_batch.attn_metadata)
        if training_batch.attn_metadata is not None:
            training_batch.attn_metadata.VSA_sparsity = 0.0  # type: ignore[attr-defined]
        return training_batch

    def _build_distill_input_kwargs(
        self,
        noise_input: torch.Tensor,
        timestep: torch.Tensor,
        text_dict: dict[str, torch.Tensor] | None,
        clean_x: torch.Tensor | None = None,
        aug_t: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Build transformer forward kwargs for ``(B, C, T, H, W)`` latents and a discrete 0..1000 timestep.

        ``encoder_hidden_states`` is ``[qwen, byt5]``, where a zero-token ByT5 tensor ``(B, 0, 1472)`` is valid. The
        all-zero ``encoder_hidden_states_image`` content selects the T2V branch (is_t2v check); passing None crashes.
        ``timestep_r`` must stay unset while use_meanflow=False. The transformer takes neither ``clean_x`` nor
        ``aug_t``, so supplying them is an error rather than a silent drop.
        """
        if clean_x is not None or aug_t is not None:
            raise NotImplementedError("Hunyuan15Model does not support clean-history teacher forcing")
        if text_dict is None:
            raise ValueError("text_dict cannot be None for HunyuanVideo 1.5 forward pass")

        arch = self._arch_config()
        batch_size = noise_input.shape[0]
        like: dict[str, Any] = {"device": noise_input.device, "dtype": noise_input.dtype}
        # HY1.5's img_in takes 65 channels: the 32 latent channels plus a
        # 1-channel conditioning mask and a 32-channel conditioning latent.
        # T2V leaves both conditioning blocks zero, mirroring
        # Hy15ImageEncodingStage + DenoisingStage on the inference path.
        cond_mask = torch.zeros(batch_size, 1, *noise_input.shape[2:], **like)
        hidden_states = torch.cat([noise_input, cond_mask, torch.zeros_like(noise_input)], dim=1)
        assert hidden_states.shape[1] == int(
            arch.in_channels), (f"packed {hidden_states.shape[1]} conditioning channels but "
                                f"img_in expects {int(arch.in_channels)}")

        # cfg_uncond.text="zero" synthesises a fresh dict carrying only the
        # primary stream; keep the inference empty-ByT5 convention.
        encoder_hidden_states_2 = text_dict.get("encoder_hidden_states_2")
        if encoder_hidden_states_2 is None:
            encoder_hidden_states_2 = torch.zeros(batch_size, 0, self._byt5_embed_dim(), **like)
        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": [text_dict["encoder_hidden_states"], encoder_hidden_states_2],
            "timestep": timestep,
            "encoder_hidden_states_image": [torch.zeros(batch_size, 729, int(arch.image_embed_dim), **like)],
        }

    def _forward(self,
                 noisy_latents: torch.Tensor,
                 timestep: torch.Tensor,
                 batch: TrainingBatch,
                 *,
                 conditional: bool,
                 cfg_uncond: dict[str, Any] | None,
                 attn_kind: Literal["dense", "vsa"],
                 r_timestep: torch.Tensor | None = None,
                 clean_x: torch.Tensor | None = None,
                 aug_t: torch.Tensor | None = None) -> torch.Tensor:
        dtype = self._get_training_dtype()
        text_dict = batch.conditional_dict if conditional else self._get_uncond_text_dict(batch, cfg_uncond=cfg_uncond)
        if conditional and text_dict is None:
            raise RuntimeError("Missing conditional_dict in TrainingBatch")
        if attn_kind not in ("dense", "vsa"):
            raise ValueError(f"Unknown attn_kind: {attn_kind!r}")

        # The method layer hands noisy_latents in (B, T, C, H, W) (Wan
        # canonical); HY1.5's transformer expects (B, C, T, H, W).
        noisy_latents = noisy_latents.permute(0, 2, 1, 3, 4)
        if noisy_latents.is_floating_point():
            noisy_latents = noisy_latents.to(dtype=dtype)

        with torch.autocast(self.device.type, dtype=dtype), set_forward_context(
                current_timestep=batch.timesteps,
                attn_metadata=batch.attn_metadata if attn_kind == "dense" else batch.attn_metadata_vsa,
        ):
            input_kwargs = self._build_distill_input_kwargs(noisy_latents,
                                                            timestep,
                                                            text_dict,
                                                            clean_x=clean_x,
                                                            aug_t=aug_t)
            if r_timestep is not None:
                # HY1.5 spells the reference timestep ``timestep_r``.
                input_kwargs["timestep_r"] = r_timestep
            model_output = self._get_transformer(timestep)(**input_kwargs)
        return model_output.permute(0, 2, 1, 3, 4)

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
        return self._forward(noisy_latents,
                             timestep,
                             batch,
                             conditional=conditional,
                             cfg_uncond=cfg_uncond,
                             attn_kind=attn_kind,
                             clean_x=clean_x,
                             aug_t=aug_t)

    def predict_velocity_with_r(self,
                                noisy_latents: torch.Tensor,
                                timestep: torch.Tensor,
                                r_timestep: torch.Tensor,
                                batch: TrainingBatch,
                                *,
                                conditional: bool,
                                cfg_uncond: dict[str, Any] | None = None,
                                attn_kind: Literal["dense", "vsa"] = "dense") -> torch.Tensor:
        """AnyFlow forward: average velocity from ``t`` back to ``r``.

        HY1.5's dual-timestep branch only exists when the arch config sets ``use_meanflow``; a reference timestep
        would otherwise be dropped.
        """
        if not bool(getattr(self._arch_config(), "use_meanflow", False)):
            raise ValueError("Hunyuan15Model.predict_velocity_with_r needs "
                             "dit_config.arch_config.use_meanflow=True: "
                             "HunyuanVideo15TimeEmbedding only builds "
                             "timestep_embedder_r when use_meanflow is set.")
        return self._forward(noisy_latents,
                             timestep,
                             batch,
                             conditional=conditional,
                             cfg_uncond=cfg_uncond,
                             attn_kind=attn_kind,
                             r_timestep=r_timestep)

    def ensure_negative_conditioning(self) -> None:
        """Encode the HY1.5 negative prompt with the Qwen encoder.

        The shared ``encode_negative_prompt`` helper does not fit HY1.5: Qwen needs ``apply_chat_template`` and
        ``output_hidden_states=True``, and its postprocess takes the mask and returns a tuple. This mirrors the
        preprocess script's ``encode_qwen_caption``, so training and the parquet data agree. Every rank encodes
        independently to avoid NCCL deadlocks when only a subset of ranks would otherwise participate.
        """
        if self.negative_prompt_embeds is not None:  # type: ignore[has-type]
            return
        assert self.training_config is not None
        tc = self.training_config
        assert tc.pipeline_config is not None
        dtype, device = self._get_training_dtype(), self.device

        from transformers import AutoTokenizer, Qwen2_5_VLTextModel

        from fastvideo.configs.pipelines.hunyuan15 import qwen_postprocess_text, qwen_preprocess_text
        from fastvideo.utils import maybe_download_model

        model_path = maybe_download_model(tc.model_path)
        max_length = int(tc.pipeline_config.text_encoder_max_lengths[0])
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_path, "tokenizer"))
        encoder = Qwen2_5_VLTextModel.from_pretrained(os.path.join(model_path, "text_encoder"),
                                                      torch_dtype=dtype).to(device).eval()

        with torch.no_grad():
            # HY1.5 encodes an empty negative prompt as "." rather than the
            # empty string (treat_empty_as_dot on the inference path).
            tokens = tokenizer.apply_chat_template(qwen_preprocess_text("."),
                                                   add_generation_prompt=True,
                                                   tokenize=True,
                                                   return_dict=True,
                                                   return_tensors="pt",
                                                   max_length=max_length,
                                                   truncation=True)
            input_ids = tokens["input_ids"].to(device)
            attention_mask = tokens.get("attention_mask")
            attention_mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask.to(device)
            outputs = encoder(input_ids=input_ids,
                              attention_mask=attention_mask,
                              output_hidden_states=True,
                              return_dict=True)
            neg_embeds, neg_mask = qwen_postprocess_text(outputs, attention_mask)
            # Trim to the valid length, as prepare_batch does: the DiT has no text-mask input.
            valid_len = int(neg_mask.sum().item())
        del encoder, tokenizer

        self.negative_prompt_embeds = neg_embeds[:, :valid_len].to(device=device, dtype=dtype)
        self.negative_prompt_attention_mask = neg_mask[:, :valid_len].to(device=device, dtype=dtype)
        # The negative prompt carries no glyph text: inference uses a
        # zero-length ByT5 tensor, not an encoded empty string.
        self.negative_prompt_embeds_2 = torch.zeros(1, 0, self._byt5_embed_dim(), device=device, dtype=dtype)
