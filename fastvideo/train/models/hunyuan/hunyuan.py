# SPDX-License-Identifier: Apache-2.0
"""Hunyuan model plugin (per-role instance).

Subclasses WanModel since HunyuanVideo uses the same FlowMatchEulerDiscreteScheduler and linear-interpolation noise
schedule. Differences: transformer class, "hunyuan" latent normalisation, forward kwargs without
encoder_attention_mask or return_dict, and flow_shift = 7.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Literal, TYPE_CHECKING

import torch

from fastvideo.pipelines import TrainingBatch
from fastvideo.training.training_utils import normalize_dit_input

from fastvideo.train.models.wan.wan import WanModel

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import TrainingConfig
    from fastvideo.train.utils.lora import LoraConfig


class HunyuanModel(WanModel):
    """HunyuanVideo per-role model; everything not overridden here is WanModel's behaviour."""

    _transformer_cls_name: str = "HunyuanVideoTransformer3DModel"

    def __init__(self,
                 *,
                 init_from: str,
                 training_config: TrainingConfig,
                 trainable: bool = True,
                 disable_custom_init_weights: bool = False,
                 flow_shift: float = 7.0,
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

    def prepare_batch(self,
                      raw_batch: dict[str, Any],
                      *,
                      generator: torch.Generator,
                      latents_source: Literal["data", "zeros"] = "data") -> TrainingBatch:
        """Same flow as Wan, but uses Hunyuan VAE normalisation."""
        self.ensure_negative_conditioning()
        assert self.training_config is not None
        tc = self.training_config
        dtype, device = self._get_training_dtype(), self.device
        encoder_hidden_states = raw_batch["text_embedding"]
        encoder_attention_mask = raw_batch["text_attention_mask"]

        if latents_source == "zeros":
            vae_config = tc.pipeline_config.vae_config.arch_config  # type: ignore[union-attr]
            num_channels = getattr(vae_config, "latent_channels", getattr(vae_config, "z_dim", 16))
            ratio = vae_config.spatial_compression_ratio
            latents = torch.zeros(encoder_hidden_states.shape[0],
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

        training_batch = TrainingBatch()
        training_batch.encoder_hidden_states = encoder_hidden_states.to(device, dtype=dtype)
        training_batch.encoder_attention_mask = encoder_attention_mask.to(device, dtype=dtype)
        training_batch.infos = raw_batch.get("info_list")
        training_batch.latents = normalize_dit_input("hunyuan", latents, self.vae)
        training_batch = self._prepare_dit_inputs(training_batch, generator)
        training_batch = self._build_attention_metadata(training_batch)

        # Shallow copy: both views share the lru_cache'd index tensors and differ only in the float ``VSA_sparsity``.
        # deepcopy would materialize all four index tensors again on every training step.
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
        """Hunyuan's forward takes neither encoder_attention_mask nor return_dict, unlike Wan's."""
        if clean_x is not None or aug_t is not None:
            raise NotImplementedError("HunyuanModel does not support clean-history teacher forcing")
        if text_dict is None:
            raise ValueError("text_dict cannot be None for Hunyuan forward pass")
        return {
            "hidden_states": noise_input.permute(0, 2, 1, 3, 4),
            "encoder_hidden_states": text_dict["encoder_hidden_states"],
            "timestep": timestep,
        }

    def ensure_negative_conditioning(self) -> None:
        """Encode the negative prompt with dual text encoders (LLaMA + CLIP).

        Every rank encodes independently to avoid NCCL deadlocks when only a subset of ranks would otherwise
        participate.
        """
        if self.negative_prompt_embeds is not None:  # type: ignore[has-type]
            return

        assert self.training_config is not None
        tc = self.training_config
        dtype, device = self._get_training_dtype(), self.device

        from transformers import AutoTokenizer, CLIPTextModel, LlamaModel

        from fastvideo.configs.pipelines.hunyuan import (clip_postprocess_text, clip_preprocess_text,
                                                         llama_postprocess_text, llama_preprocess_text)
        from fastvideo.utils import PRECISION_TO_TYPE, maybe_download_model

        model_path = maybe_download_model(tc.model_path)
        precisions = tc.pipeline_config.text_encoder_precisions
        llama_dtype, clip_dtype = PRECISION_TO_TYPE[precisions[0]], PRECISION_TO_TYPE[precisions[1]]

        def encode(index: int, encoder_cls: Any, encoder_dtype: torch.dtype, suffix: str, preprocess: Any,
                   postprocess: Any, **forward_kwargs: Any) -> torch.Tensor:
            """Encode the empty prompt; the encoder is released on return, before the next one loads."""
            tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_path, f"tokenizer{suffix}"))
            encoder = encoder_cls.from_pretrained(os.path.join(model_path, f"text_encoder{suffix}"),
                                                  torch_dtype=encoder_dtype).to(device).eval()
            tokenizer_kwargs = dict(tc.pipeline_config.text_encoder_configs[index].tokenizer_kwargs)
            with torch.no_grad():
                inputs = tokenizer(preprocess(""), **tokenizer_kwargs).to(device)
                return postprocess(encoder(**inputs, **forward_kwargs)).squeeze(0)

        llama_embeds = encode(0,
                              LlamaModel,
                              llama_dtype,
                              "",
                              llama_preprocess_text,
                              llama_postprocess_text,
                              output_hidden_states=True)
        clip_pooled = encode(1, CLIPTextModel, clip_dtype, "_2", clip_preprocess_text, clip_postprocess_text)

        # Combine as [pooled_clip_row, llama_embeds]; the mask covers the whole sequence.
        pooled_row = torch.zeros(llama_embeds.shape[-1], device=device)
        pooled_row[:clip_pooled.shape[-1]] = clip_pooled
        neg_embeds = torch.cat([pooled_row[None], llama_embeds])[None].to(device=device, dtype=dtype)
        self.negative_prompt_attention_mask = torch.ones(neg_embeds.shape[:2], device=device, dtype=dtype)
        self.negative_prompt_embeds = neg_embeds
