# SPDX-License-Identifier: Apache-2.0
"""T5-Gemma encoder wrapper for daVinci-MagiHuman.

Wraps `transformers.models.t5gemma.T5GemmaEncoderModel` on
`google/t5gemma-9b-9b-ul2` (a gated Google repo) with the same lazy-loading
pattern as `fastvideo/models/encoders/gemma.py`. There are no connector layers
on top: the pipeline prompt-preprocessing stage handles pad-or-trim to
`text_len` and exposes both the padded embedding and the original length.
"""
from __future__ import annotations

from typing import Iterable

import torch

from fastvideo.configs.models.encoders import BaseEncoderOutput, TextEncoderConfig
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.attention.selector import effective_attention_backend
from fastvideo.platforms import AttentionBackendEnum


class T5GemmaEncoderModel(TextEncoder):
    """Thin wrapper that loads HuggingFace's `T5GemmaEncoderModel` on first use.

    `last_hidden_state` is [B, L, 3584], matching MagiHuman's `context.half()`
    output.
    """

    _supported_attention_backends = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA)

    def __init__(self, config: TextEncoderConfig) -> None:
        super().__init__(config)
        self.t5gemma_model_path: str = config.arch_config.t5gemma_model_path
        self.t5gemma_dtype: str = config.arch_config.t5gemma_dtype
        self._t5gemma_model = None

    def named_parameters(self, prefix: str = "", recurse: bool = True):
        # The upstream encoder's parameters are managed by HF. Hide them so
        # FastVideo's weight loader does not look for them in the converted repo.
        for name, param in super().named_parameters(prefix=prefix, recurse=recurse):
            if not name.startswith("_t5gemma_model.") and name != "_t5gemma_model":
                yield name, param

    def _build_t5gemma_model(self, device: torch.device | None = None):
        from transformers.models.t5gemma import T5GemmaEncoderModel as HFEncoder

        if not self.t5gemma_model_path:
            raise ValueError("t5gemma_model_path must be set. Expected "
                             "`google/t5gemma-9b-9b-ul2` or a local path to an "
                             "equivalent T5-Gemma encoder.")
        model = HFEncoder.from_pretrained(
            self.t5gemma_model_path,
            is_encoder_decoder=False,
            dtype=getattr(torch, self.t5gemma_dtype, torch.bfloat16),
        )
        if effective_attention_backend(self.config) == AttentionBackendEnum.TORCH_SDPA:
            for attr in ("attn_implementation", "_attn_implementation"):
                if hasattr(model.config, attr):
                    setattr(model.config, attr, "sdpa")
        if device is not None:
            model = model.to(device=device)
        model.eval()
        return model

    @property
    def t5gemma_model(self):
        if self._t5gemma_model is None:
            # Loads on CPU; `forward` moves the model to the input's device.
            self._t5gemma_model = self._build_t5gemma_model()
        return self._t5gemma_model

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseEncoderOutput:
        # Read the device before the lazy load, so a bad input fails without loading the model.
        ref = input_ids if input_ids is not None else inputs_embeds
        target_device = ref.device if ref is not None else None
        model = self.t5gemma_model
        if target_device is not None:
            first_param = next(model.parameters(), None)
            if first_param is not None and first_param.device != target_device:
                model = model.to(device=target_device)
                self._t5gemma_model = model
        outputs = model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
        )
        # MagiHuman casts to fp16 at this point; keep the raw dtype here and
        # leave precision management to the pipeline's postprocess stage.
        return BaseEncoderOutput(
            last_hidden_state=outputs["last_hidden_state"],
            hidden_states=getattr(outputs, "hidden_states", None),
            attention_mask=attention_mask,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # `TextEncoderLoader.load_model()` calls this unconditionally. The empty
        # set matches the filtered `named_parameters()`, so its strict-load
        # check passes.
        for _ in weights:
            pass
        return set()


EntryClass = T5GemmaEncoderModel
