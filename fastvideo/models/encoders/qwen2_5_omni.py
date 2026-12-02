# SPDX-License-Identifier: Apache-2.0
"""HF-backed Qwen2.5-Omni Thinker wrapper for Kandinsky S2V.

Kandinsky S2V conditions on two outputs of the same Thinker: its last hidden
states over the prompt, and its audio tower's features for the speech track.
Both come from the Transformers implementation unchanged, so it is loaded
through Transformers rather than reimplemented: it runs once per generation,
not once per denoising step.
"""
from typing import Any

import torch
from torch import nn

from fastvideo.configs.models.encoders.qwen2_5_omni import Qwen2_5OmniThinkerConfig
from fastvideo.models.encoders.base import TextEncoder


class Qwen2_5OmniThinkerForConditionalGeneration(TextEncoder):
    """Loads the Transformers Qwen2.5-Omni Thinker for Kandinsky S2V conditioning."""

    supports_hf_from_pretrained = True

    def __init__(self, config: Qwen2_5OmniThinkerConfig) -> None:
        super().__init__(config)
        self.config = config

    @classmethod
    def from_pretrained_local(
        cls,
        model_path: str,
        model_config: Qwen2_5OmniThinkerConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> nn.Module:
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration as HFThinker

        model = HFThinker.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).eval()
        if device.type != "cpu":
            model = model.to(device)
        return model

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("Qwen2_5OmniThinkerForConditionalGeneration is loaded through Transformers "
                                  "via from_pretrained_local().")


EntryClass = Qwen2_5OmniThinkerForConditionalGeneration
