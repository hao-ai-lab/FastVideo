# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from fastvideo.configs.models.dits.qwen_image21 import QwenImage21Config
from fastvideo.configs.models.encoders.qwen_image21 import QwenImage21Qwen3VLConfig
from fastvideo.configs.models.vaes.qwen_image21 import QwenImage21VAEConfig
from fastvideo.configs.pipelines.base import PipelineConfig


@dataclass
class QwenImage21PipelineConfig(PipelineConfig):
    dit_config: QwenImage21Config = field(default_factory=QwenImage21Config)
    vae_config: QwenImage21VAEConfig = field(default_factory=QwenImage21VAEConfig)
    text_encoder_configs: tuple[QwenImage21Qwen3VLConfig, ...] = field(
        default_factory=lambda: (QwenImage21Qwen3VLConfig(),)
    )
    text_encoder_precisions: tuple[str, ...] = ("bf16",)
    dit_precision: str = "bf16"
    vae_precision: str = "bf16"
    vae_tiling: bool = True
    vae_sp: bool = False
    output_channels: int = 4
    flow_shift: float | None = None
    scheduler_step_in_fp32: bool = True
    reference_resolution: int = 1024
    use_kv_cache: bool = True
    kv_cache_device: str = "cpu"
