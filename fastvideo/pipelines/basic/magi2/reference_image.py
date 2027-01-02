# SPDX-License-Identifier: Apache-2.0
# Ported from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/pipeline/inference_engine.py and inference/model/qwen35.py.
"""Reference-image conditioning for MAGI-2 Preview image-to-video.

MAGI-2 does not overwrite the first video latent with the image, unlike
Wan TI2V. The image is VAE-encoded on its own and appended to every sample's
sequence as clean tokens after the text:

``[video | audio | text | <Figure 1> special token | image tokens]``

The prompt is extended with ``The first frame refers to <Figure 1>``. The
special token is the mean of the prompt embedding over the tokens that spell
``<Figure 1>``; it routes as text, while the image tokens route as video.
Both sit past the clip on the RoPE time axis with diffusion time 0.
"""

from __future__ import annotations

import json
from typing import Any

import PIL.Image
import torch

from fastvideo.models.vision_utils import normalize, numpy_to_pt, pil_to_numpy, resize

# The release supports several images keyed ``<Figure N>``; a single image is
# ``<Figure 1>``, the only key the prompt hint mentions.
FIGURE_TOKEN = "<Figure 1>"
_REFERENCE_HINT = "The first frame refers to <Figure 1>"
# diffusers' VideoProcessor(vae_scale_factor=2 * 16) floors the image size to
# a multiple of 32 before encoding.
_SIZE_MULTIPLE = 32


def add_figure_reference(prompt: str) -> str:
    """Point the prompt at the conditioning image.

    A JSON-object prompt gets ``reference_layer`` set (rendered by the prompt
    normalizer); any other prompt gets the hint appended with no separator,
    exactly as the release does.
    """
    try:
        prompt_obj = json.loads(prompt)
        if not isinstance(prompt_obj, dict):
            raise ValueError("prompt JSON is not an object")
        prompt_obj["reference_layer"] = [_REFERENCE_HINT]
        return json.dumps(prompt_obj, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt + "reference_layer:" + _REFERENCE_HINT


def resizepad(image: PIL.Image.Image, th: int, tw: int) -> PIL.Image.Image:
    """Letterbox ``image`` into a ``th x tw`` white canvas (no cropping)."""
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size, width: {w}, height: {h}")
    scale = min(tw / w, th / h)
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))
    resized = image.convert("RGB").resize((target_w, target_h), resample=PIL.Image.Resampling.LANCZOS)
    canvas = PIL.Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
    return canvas


def reference_image_size(image: PIL.Image.Image, height: int, width: int, ref_image_type: str) -> tuple[int, int]:
    """Canvas size ``(h, w)`` before the multiple-of-32 floor.

    ``original`` scales the long edge to the generation's long edge, keeping
    the image's aspect ratio; ``square`` is a fixed 320x320.
    """
    if ref_image_type == "square":
        return 320, 320
    if ref_image_type != "original":
        raise ValueError(f"Invalid ref_image_type: {ref_image_type}")
    max_length = max(height, width)
    if image.width > image.height:
        return max(1, int(image.height * max_length / image.width)), max_length
    return max_length, max(1, int(image.width * max_length / image.height))


def preprocess_reference_image(image: PIL.Image.Image,
                               height: int,
                               width: int,
                               ref_image_type: str = "original",
                               dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Pixels in ``[-1, 1]`` as ``[1, 3, 1, H, W]`` float32, ready for the VAE.

    ``height``/``width`` are the generation size. The release rounds the
    pixels through the pipeline dtype (bf16) before the fp32 VAE encode. An
    edge too short for one multiple of 32 is stretched to 32.
    """
    target_h, target_w = reference_image_size(image, height, width, ref_image_type)
    canvas = resizepad(image, target_h, target_w)
    out_h = max(_SIZE_MULTIPLE, target_h - target_h % _SIZE_MULTIPLE)
    out_w = max(_SIZE_MULTIPLE, target_w - target_w % _SIZE_MULTIPLE)
    canvas = resize(canvas, out_h, out_w)
    pixels = normalize(numpy_to_pt(pil_to_numpy(canvas)))
    return pixels.to(dtype=dtype).unsqueeze(2)[:, :3].float()


def figure_token_indices(tokenizer: Any, normalized_prompt: str, target: str, max_length: int) -> list[int]:
    """Indices of the prompt tokens that overlap ``target``'s characters."""
    inputs = tokenizer([normalized_prompt],
                       return_tensors="pt",
                       padding="longest",
                       return_offsets_mapping=True,
                       max_length=max_length,
                       truncation=True)
    start_char = normalized_prompt.find(target)
    if start_char == -1:
        return []
    end_char = start_char + len(target)
    indices: list[int] = []
    for index, (start, end) in enumerate(inputs["offset_mapping"][0].tolist()):
        if start == 0 and end == 0 and index != 0:
            continue
        if max(start, start_char) < min(end, end_char):
            indices.append(index)
    return indices


def pool_special_token(prompt_embeds: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """Mean of ``prompt_embeds [1, L, D]`` over ``indices`` (zeros if none): ``[D]``."""
    if not indices:
        return torch.zeros(prompt_embeds.shape[-1], device=prompt_embeds.device, dtype=prompt_embeds.dtype)
    return prompt_embeds[0, indices, :].mean(dim=0).clone()


__all__ = [
    "FIGURE_TOKEN",
    "add_figure_reference",
    "figure_token_indices",
    "pool_special_token",
    "preprocess_reference_image",
    "reference_image_size",
    "resizepad",
]
