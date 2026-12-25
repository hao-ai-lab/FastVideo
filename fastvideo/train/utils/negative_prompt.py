# SPDX-License-Identifier: Apache-2.0
"""Per-rank negative-prompt encoding shared by training model plugins.

Every rank loads the (small) text encoder. Encoding only on rank 0 and
broadcasting ran ``Pipeline.from_pretrained`` asymmetrically across ranks,
which deadlocked on any collective fired during text-encoder load (FSDP
device-mesh init, weight broadcast, etc.).
"""

from __future__ import annotations

import gc
import os
from typing import TYPE_CHECKING

import torch
from transformers import AutoTokenizer

from fastvideo.forward_context import set_forward_context
from fastvideo.models.loader.component_loader import TextEncoderLoader
from fastvideo.train.utils.moduleloader import make_inference_args
from fastvideo.utils import maybe_download_model

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import TrainingConfig


def _release_encoder_memory() -> None:
    """Free the just-deleted text encoder's weights now instead of at the next full garbage collection.

    Parallel layers store their bound ``weight_loader`` on each parameter (``set_weight_attrs``), so every
    layer and its parameters form a reference cycle that ``del`` cannot break. ``gc.collect()`` frees the
    weights (21.2 GiB allocated for the Wan2.1 UMT5 encoder on GB10); ``empty_cache()`` then returns the
    cached blocks to the device, which on unified memory is also host memory.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_negative_prompt(
    training_config: TrainingConfig,
    *,
    prompt: str,
    device: torch.device,
    dtype: torch.dtype,
    encoder_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``prompt`` with ``text_encoder_configs[encoder_index]``; return ``(embeds, mask)`` as ``dtype``."""
    pipeline_config = training_config.pipeline_config
    if pipeline_config is None:
        raise ValueError("training_config.pipeline_config is required for negative prompt encoding")

    encoder_configs = pipeline_config.text_encoder_configs
    postprocess_funcs = pipeline_config.postprocess_text_funcs
    preprocess_funcs = getattr(pipeline_config, "preprocess_text_funcs", None)
    if not 0 <= encoder_index < len(encoder_configs):
        raise IndexError(f"encoder_index {encoder_index} out of range for "
                         f"text_encoder_configs (len={len(encoder_configs)})")
    postprocess_text = postprocess_funcs[encoder_index]
    preprocess_text = preprocess_funcs[encoder_index] if preprocess_funcs is not None else None

    # HF convention: text_encoder / tokenizer, then text_encoder_2 / tokenizer_2, etc.
    suffix = "" if encoder_index == 0 else f"_{encoder_index + 1}"
    model_path = maybe_download_model(training_config.model_path)
    inference_args = make_inference_args(training_config, model_path=model_path)
    # Keep the encoder on-device; CPU offload would init an FSDP device
    # mesh and reintroduce the collective at load time.
    inference_args.text_encoder_cpu_offload = False

    text_encoder = TextEncoderLoader().load(os.path.join(model_path, f"text_encoder{suffix}"),
                                            inference_args).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(model_path, f"tokenizer{suffix}"))
    tok_kwargs = dict(encoder_configs[encoder_index].tokenizer_kwargs)
    text = preprocess_text(prompt) if preprocess_text is not None else prompt

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        text_inputs = tokenizer(text, **tok_kwargs).to(device)
        outputs = text_encoder(input_ids=text_inputs.input_ids, attention_mask=text_inputs.attention_mask)
        # Mirror TextEncodingStage: postprocess reads outputs.attention_mask.
        outputs.attention_mask = text_inputs["attention_mask"]
        embeds = postprocess_text(outputs).to(device=device, dtype=dtype)
        mask = text_inputs["attention_mask"].to(device=device, dtype=dtype)

    del text_encoder, tokenizer, outputs, text_inputs
    _release_encoder_memory()
    return embeds, mask
