# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image text-to-image component and solver settings."""

from dataclasses import dataclass, field
from typing import Any

from fastvideo.configs.models import EncoderConfig
from fastvideo.configs.models.dits.moss_image import MossImageConfig
from fastvideo.configs.models.encoders.qwen3_5 import Qwen3_5TextConfig
from fastvideo.configs.models.vaes.flux2vae import Flux2VAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig


class _MossTextConfig(Qwen3_5TextConfig):
    """The release stores the whole Qwen3.5 VLM. Only its language tower conditions the DiT."""

    def update_model_arch(self, source_model_dict: dict[str, Any]) -> None:
        if source_model_dict.get("architectures") == ["Qwen3_5Model"]:
            source_model_dict = dict(source_model_dict["text_config"], architectures=["Qwen3_5TextModel"])
        super().update_model_arch(source_model_dict)


@dataclass
class MossImagePipelineConfig(PipelineConfig):
    dit_config: MossImageConfig = field(default_factory=MossImageConfig)
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (_MossTextConfig(), ))
    text_encoder_precisions: tuple[str, ...] = ("bf16", )
    vae_config: Flux2VAEConfig = field(default_factory=Flux2VAEConfig)
    vae_tiling: bool = False
    vae_sp: bool = False
    dit_precision: str = "bf16"
    vae_precision: str = "fp32"
    embedded_cfg_scale: float | None = None
    disable_autocast: bool = True
    scheduler_step_in_fp32: bool = True
    flow_shift: float = 5.0
    max_seq_len: int = 4096
    # Zero-based main blocks to omit on the negative branch. An empty tuple gives ordinary CFG.
    slg_layers: tuple[int, ...] = (22, )
    slg_start_step: int = 0

    def resolve_checkpoint_settings(self, fastvideo_args: Any) -> None:
        self.disable_autocast = True
        fastvideo_args.disable_autocast = True
