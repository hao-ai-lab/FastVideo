# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image prompt handling and negative-branch guidance."""

from collections.abc import Sequence
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.input_validation import InputValidationStage
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage


class MossImageInputStage(InputValidationStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if batch.negative_prompt is None:
            batch.negative_prompt = ""
        if batch.num_frames != 1 or batch.num_videos_per_prompt != 1:
            raise ValueError("MOSS-Image generates one image per request")
        if any(not size or size < 16 or size % 16 for size in (batch.height, batch.width)):
            raise ValueError("MOSS-Image height and width must be positive multiples of 16")
        if batch.latents is not None:
            channels = fastvideo_args.pipeline_config.dit_config.num_channels_latents
            expected = (1, channels, 1, batch.height // 16, batch.width // 16)
            if batch.latents.ndim == 4:
                batch.latents = batch.latents.unsqueeze(2)
            if batch.latents.shape != expected:
                raise ValueError(f"Expected packed MOSS-Image latents of shape {expected}")
        return super().forward(batch, fastvideo_args)


class MossImageTextEncodingStage(TextEncodingStage):
    """Qwen3.5's final hidden state, including the complete chat template and assistant header."""

    @torch.no_grad()
    def encode_text(
        self,
        text: str | list[str],
        fastvideo_args: FastVideoArgs,
        encoder_index: int | list[int] | None = None,
        return_attention_mask: bool = False,
        return_type: str = "list",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_length: int | Sequence[int | None] | None = None,
        truncation: bool | None = None,
        padding: bool | str | None = None,
    ):
        prompts = [text] if isinstance(text, str) else text
        if len(prompts) != 1:
            raise ValueError("MOSS-Image encodes one prompt per request")
        if isinstance(max_length, Sequence):
            max_length = max_length[0]
        limit = fastvideo_args.pipeline_config.max_seq_len
        max_length = limit if max_length is None else max_length
        if not 1 <= limit <= 4096 or not 1 <= max_length <= 4096:
            raise ValueError("MOSS-Image max_sequence_length must be between 1 and 4096")
        tokenizer, encoder = self.tokenizers[0], self.text_encoders[0]
        messages = [{"role": "user", "content": prompts[0]}]
        formatted = tokenizer.apply_chat_template(messages,
                                                  tokenize=False,
                                                  add_generation_prompt=True,
                                                  enable_thinking=True)
        inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=min(limit, max_length))
        target = torch.device(device) if device is not None else get_local_torch_device()
        param = next(encoder.parameters(), None)
        move = param is not None and not isinstance(param, DTensor) and param.device != target
        if move:
            encoder.to(target)
        try:
            with set_forward_context(current_timestep=0, attn_metadata=None):
                output = encoder(input_ids=inputs["input_ids"].to(target), output_hidden_states=False)
            embeds = output.last_hidden_state.to(device=target, dtype=dtype, copy=True)
        finally:
            if move and fastvideo_args.text_encoder_cpu_offload:
                encoder.to("cpu")
        mask = torch.ones(embeds.shape[:2], device=target, dtype=torch.bool)
        return self.return_embeds([embeds], [mask], return_type, return_attention_mask, [0])


class MossImageDenoisingStage(DenoisingStage):
    """Each step has the standard positive pass and, for CFG, a possibly shortened negative pass."""

    def prepare_model_kwargs(self, batch, fastvideo_args) -> tuple[dict[str, Any], dict[str, Any]]:
        config = fastvideo_args.pipeline_config
        if not config.slg_layers or not batch.do_classifier_free_guidance:
            return {}, {}
        if type(config.slg_start_step) is not int or config.slg_start_step < 0:
            raise ValueError("slg_start_step must be a nonnegative integer")
        return {}, {
            "skip_layers": tuple(config.slg_layers),
            "slg_start_step": config.slg_start_step,
            "layerwise_offload": fastvideo_args.dit_layerwise_offload,
        }
