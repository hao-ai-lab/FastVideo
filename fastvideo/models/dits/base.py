# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from fastvideo.configs.models import DiTConfig
from fastvideo.platforms import AttentionBackendEnum


class BaseDiT(nn.Module, ABC):
    _fsdp_shard_conditions: list = []
    _compile_conditions: list = []
    param_names_mapping: dict
    reverse_param_names_mapping: dict
    hidden_size: int
    num_attention_heads: int
    num_channels_latents: int
    _supported_attention_backends: tuple[AttentionBackendEnum, ...] = (
        DiTConfig()._supported_attention_backends
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("_fsdp_shard_conditions", "param_names_mapping", "_compile_conditions"):
            if not hasattr(cls, name):
                raise AttributeError(f"Subclasses of BaseDiT must define '{name}' class variable")

    def __init__(self, config: DiTConfig, hf_config: dict[str, Any], **kwargs: Any) -> None:
        super().__init__()
        self.config = config
        self.hf_config = hf_config
        if not self.supported_attention_backends:
            raise ValueError(f"Subclass {type(self).__name__} must define _supported_attention_backends")

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        guidance=None,
        **kwargs,
    ) -> torch.Tensor:
        pass

    def __post_init__(self) -> None:
        for name in ("hidden_size", "num_attention_heads", "num_channels_latents"):
            if not hasattr(self, name):
                raise AttributeError(f"Subclasses of BaseDiT must define '{name}' instance variable")

    @property
    def supported_attention_backends(self) -> tuple[AttentionBackendEnum, ...]:
        return self._supported_attention_backends

    def preprocess_loaded_weight(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    @property
    def _fastvideo_shard_cache_key_extra(self) -> Any:
        return None

    def inference_config_overrides(self) -> dict[str, Any]:
        return {}

    def inference_export_expected_shape(
        self,
        output_key: str,
        base_shape: tuple[int, ...],
    ) -> tuple[int, ...]:
        return tuple(base_shape)
