# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits import Kandinsky5VideoConfig
from fastvideo.configs.models.encoders import BaseEncoderOutput, CLIPTextConfig
from fastvideo.configs.models.encoders.reason1 import Reason1Config
from fastvideo.configs.models.vaes import HunyuanVAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig, preprocess_text

# Checkpoints were trained with exact wording including "promt" and "scren"; changing them shifts the 129-token crop.
KANDINSKY5_PROMPT_TEMPLATE = "\n".join((
    "<|im_start|>system\nYou are a promt engineer. Describe the video in detail.",
    "Describe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.",
    "Describe the location of the video, main characters or objects and their action.",
    "Describe the dynamism of the video and presented actions.",
    "Name the visual style of the video: whether it is a professional footage, user generated content, some kind of animation, video game or scren content.",
    "Describe the visual effects, postprocessing and transitions if they are presented in the video.",
    "Pay attention to the order of key actions shown in the scene.<|im_end|>",
    "<|im_start|>user\n{}<|im_end|>",
))
KANDINSKY5_PROMPT_TEMPLATE_ENCODE_START_IDX = 129


def _kandinsky_qwen_postprocess(
    outputs: BaseEncoderOutput,
    mask: torch.Tensor,
    label: str,
    crop_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if outputs.hidden_states is None:
        raise RuntimeError(f"{label} Qwen prompt embeddings require hidden_states.")
    last = outputs.hidden_states[-1]
    embeds = last[:, crop_start:]
    cropped_mask = mask[:, crop_start:]
    if embeds.shape[1] == 0:
        return last[:, -1:], torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=mask.device)
    return embeds, cropped_mask


def _kandinsky_clip_postprocess(outputs: BaseEncoderOutput, label: str) -> torch.Tensor:
    if outputs.pooler_output is None:
        raise RuntimeError(f"{label} CLIP pooled output is required.")
    return outputs.pooler_output


def _configure_kandinsky_encoders(cfg: Any, label: str, *, load_encoder: bool) -> None:
    if len(cfg.text_encoder_configs) != 2:
        raise ValueError(
            f"{label} pipeline requires exactly 2 text encoders (qwen and clip), "
            f"but got {len(cfg.text_encoder_configs)} encoder(s)."
        )
    if len(cfg.text_encoder_precisions) != 2:
        raise ValueError(
            f"{label} pipeline requires exactly 2 text encoder precisions, "
            f"but got {len(cfg.text_encoder_precisions)}."
        )
    if len(cfg.text_encoder_max_lengths) != 2:
        raise ValueError(
            f"{label} pipeline requires exactly 2 text encoder max lengths, "
            f"but got {len(cfg.text_encoder_max_lengths)}."
        )
    cfg.vae_config.load_encoder = load_encoder
    cfg.vae_config.load_decoder = True

    qwen_arch = cfg.text_encoder_configs[0].arch_config
    qwen_arch.output_hidden_states = True
    qwen_arch.tokenizer_kwargs.update({"padding": True, "truncation": True, "return_tensors": "pt"})

    clip_arch = cfg.text_encoder_configs[1].arch_config
    clip_arch.tokenizer_kwargs.update({
        "padding": "max_length",
        "max_length": 77,
        "truncation": True,
        "add_special_tokens": True,
        "return_tensors": "pt",
    })


def kandinsky5_qwen_preprocess_text(prompt: str) -> str:
    return KANDINSKY5_PROMPT_TEMPLATE.format(prompt if prompt.strip() else ".")


def kandinsky5_qwen_postprocess_text(
    outputs: BaseEncoderOutput,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _kandinsky_qwen_postprocess(outputs, mask, "Kandinsky5", KANDINSKY5_PROMPT_TEMPLATE_ENCODE_START_IDX)


def kandinsky5_clip_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    return _kandinsky_clip_postprocess(outputs, "Kandinsky5")


@dataclass
class Kandinsky5T2VConfig(PipelineConfig):
    dit_config: DiTConfig = field(default_factory=Kandinsky5VideoConfig)
    vae_config: VAEConfig = field(default_factory=HunyuanVAEConfig)

    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (Reason1Config(), CLIPTextConfig()))
    preprocess_text_funcs: tuple[Callable[[str], Any], ...] = field(
        default_factory=lambda: (kandinsky5_qwen_preprocess_text, preprocess_text)
    )
    postprocess_text_funcs: tuple[Callable[..., Any], ...] = field(
        default_factory=lambda: (kandinsky5_qwen_postprocess_text, kandinsky5_clip_postprocess_text)
    )

    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16", "bf16"))
    text_encoder_max_lengths: tuple[int, ...] = field(
        default_factory=lambda: (KANDINSKY5_PROMPT_TEMPLATE_ENCODE_START_IDX + 512, 77)
    )

    flow_shift: float | None = 5.0
    vae_tiling: bool = True

    def __post_init__(self) -> None:
        _configure_kandinsky_encoders(self, "Kandinsky5", load_encoder=False)


@dataclass
class Kandinsky5I2VConfig(Kandinsky5T2VConfig):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.vae_config.load_encoder = True


@dataclass
class Kandinsky5DMDConfig(Kandinsky5T2VConfig):
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 750, 500, 250])
