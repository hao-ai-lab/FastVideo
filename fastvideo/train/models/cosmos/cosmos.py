# SPDX-License-Identifier: Apache-2.0
"""Cosmos 2.5 model plugin (per-role instance).

Subclasses WanModel since Cosmos uses the same FlowMatchEulerDiscreteScheduler. Differences: "cosmos" latent
normalisation, hidden_states in (B, C, T, H, W), condition_mask + padding_mask + fps instead of an
encoder_attention_mask, a single text encoder, and flow_shift = 1.0.
"""

from __future__ import annotations

import copy
from typing import Any, Literal, TYPE_CHECKING

import torch

from fastvideo.forward_context import set_forward_context
from fastvideo.pipelines import TrainingBatch
from fastvideo.training.training_utils import normalize_dit_input

from fastvideo.train.models.wan.wan import WanModel

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import TrainingConfig


class CosmosModel(WanModel):
    """Cosmos 2.5 per-role model.

    Noising is the parent's flow-matching interpolation ``x_t = (1 - sigma) * x_0 + sigma * noise``. The transformer
    takes raw latents (no preconditioning) with the raw sigma as its timestep, and predicts a velocity.
    """

    _transformer_cls_name: str = "Cosmos25Transformer3DModel"

    def __init__(self,
                 *,
                 init_from: str,
                 training_config: TrainingConfig,
                 trainable: bool = True,
                 disable_custom_init_weights: bool = False,
                 flow_shift: float = 1.0,
                 enable_gradient_checkpointing_type: str | None = None,
                 transformer_override_safetensor: str | None = None) -> None:
        super().__init__(init_from=init_from,
                         training_config=training_config,
                         trainable=trainable,
                         disable_custom_init_weights=disable_custom_init_weights,
                         flow_shift=flow_shift,
                         enable_gradient_checkpointing_type=enable_gradient_checkpointing_type,
                         transformer_override_safetensor=transformer_override_safetensor)

    def prepare_batch(self,
                      raw_batch: dict[str, Any],
                      *,
                      generator: torch.Generator,
                      latents_source: Literal["data", "zeros"] = "data") -> TrainingBatch:
        """Same flow as Wan, but uses Cosmos VAE normalisation."""
        self.ensure_negative_conditioning()
        assert self.training_config is not None
        tc = self.training_config
        dtype, device = self._get_training_dtype(), self.device
        encoder_hidden_states = raw_batch["text_embedding"]
        encoder_attention_mask = raw_batch["text_attention_mask"]

        if latents_source == "zeros":
            vae_config = tc.pipeline_config.vae_config.arch_config  # type: ignore[union-attr]
            num_channels = getattr(vae_config, "z_dim", getattr(vae_config, "latent_channels", 16))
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
        training_batch.latents = normalize_dit_input("cosmos", latents, self.vae)
        training_batch = self._prepare_dit_inputs(training_batch, generator)
        training_batch = self._build_attention_metadata(training_batch)

        # Shallow copy: both views share the lru_cache'd index tensors and differ only in the float ``VSA_sparsity``.
        # deepcopy would materialize all four index tensors again on every training step.
        training_batch.attn_metadata_vsa = copy.copy(training_batch.attn_metadata)
        if training_batch.attn_metadata is not None:
            training_batch.attn_metadata.VSA_sparsity = 0.0  # type: ignore[attr-defined]
        return training_batch

    def predict_noise(self,
                      noisy_latents: torch.Tensor,
                      timestep: torch.Tensor,
                      batch: TrainingBatch,
                      *,
                      conditional: bool,
                      cfg_uncond: dict[str, Any] | None = None,
                      attn_kind: Literal["dense", "vsa"] = "dense") -> torch.Tensor:
        text_dict = batch.conditional_dict if conditional else self._get_uncond_text_dict(batch, cfg_uncond=cfg_uncond)
        if conditional and text_dict is None:
            raise RuntimeError("Missing conditional_dict in TrainingBatch")
        if attn_kind not in ("dense", "vsa"):
            raise ValueError(f"Unknown attn_kind: {attn_kind!r}")
        attn_metadata = batch.attn_metadata if attn_kind == "dense" else batch.attn_metadata_vsa

        # (B, T, C, H, W), the Wan canonical layout, to the transformer's (B, C, T, H, W).
        noisy_latents = noisy_latents.permute(0, 2, 1, 3, 4)
        assert batch.sigmas is not None
        # Cosmos 2.5 timestep = raw sigma (matching the inference convention where scheduler timestep * 0.001 = sigma).
        cosmos_timestep = batch.sigmas.flatten()[:noisy_latents.shape[0]]
        with torch.autocast(self.device.type, dtype=noisy_latents.dtype), set_forward_context(
                current_timestep=batch.timesteps,
                attn_metadata=attn_metadata,
        ):
            input_kwargs = self._build_distill_input_kwargs(noisy_latents, cosmos_timestep, text_dict)
            model_output = self._get_transformer(timestep)(**input_kwargs)
        return model_output.permute(0, 2, 1, 3, 4)

    def _build_distill_input_kwargs(
        self,
        noise_input: torch.Tensor,
        timestep: torch.Tensor,
        text_dict: dict[str, torch.Tensor] | None,
    ) -> dict[str, Any]:
        """Transformer kwargs for ``(B, C, T, H, W)`` latents, without conditioning frames or padding (T2W)."""
        if text_dict is None:
            raise ValueError("text_dict cannot be None for Cosmos forward")
        b, _, t, h, w = noise_input.shape
        return {
            "hidden_states": noise_input,
            "encoder_hidden_states": text_dict["encoder_hidden_states"],
            # Cosmos 2.5 expects timestep as (B, 1) for T2W.
            "timestep": timestep.unsqueeze(1) if timestep.ndim == 1 else timestep,
            "condition_mask": torch.zeros(b, 1, t, h, w, device=noise_input.device, dtype=noise_input.dtype),
            "padding_mask": torch.zeros(1, 1, h, w, device=noise_input.device, dtype=noise_input.dtype),
            "fps": 16
        }

    def ensure_negative_conditioning(self) -> None:
        """Create a zero placeholder for the negative (unconditional) prompt embeddings.

        Cosmos 2.5 uses Reason1 (Qwen2.5-VL), which is expensive to load. Only ``training_cfg_rate=0`` is supported,
        where the negative embedding is never used; a positive rate is rejected here rather than silently training
        with zero-vector "unconditional" inputs.
        """
        if self.negative_prompt_embeds is not None:  # type: ignore[has-type]
            return

        assert self.training_config is not None
        tc = self.training_config
        cfg_rate = float(tc.data.training_cfg_rate or 0.0)
        if cfg_rate > 0.0:
            raise NotImplementedError("Cosmos 2.5 currently only supports training_cfg_rate=0; "
                                      f"got training_cfg_rate={cfg_rate}. Real negative-prompt "
                                      "embeddings via Reason1 (Qwen2.5-VL) are not implemented "
                                      "yet — using the zero placeholder with CFG dropout would "
                                      "train against zero-vector \"unconditional\" inputs and "
                                      "produce wrong gradients. Set "
                                      "training.data.training_cfg_rate=0.")

        # Embedding dimension from the pipeline's text encoder, else Reason1 full_concat (100352).
        text_enc_cfgs = tc.pipeline_config.text_encoder_configs
        embed_dim = getattr(text_enc_cfgs[0].arch_config, "hidden_size", 100352) if text_enc_cfgs else 100352
        num_tokens = 512  # Reason1 default padding length
        dtype = self._get_training_dtype()
        neg_embeds = torch.zeros(1, num_tokens, embed_dim, device=self.device, dtype=dtype)
        self.negative_prompt_attention_mask = torch.ones(1, num_tokens, device=self.device, dtype=dtype)
        self.negative_prompt_embeds = neg_embeds
