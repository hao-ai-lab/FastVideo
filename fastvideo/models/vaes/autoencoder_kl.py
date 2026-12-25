# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from diffusers import AutoencoderKL as _DiffusersAutoencoderKL

from fastvideo.configs.models import VAEConfig

_TUPLE_FIELDS = (
    "down_block_types",
    "up_block_types",
    "block_out_channels",
    "latents_mean",
    "latents_std",
)

_PASSTHROUGH_FIELDS = (
    "in_channels",
    "out_channels",
    "layers_per_block",
    "act_fn",
    "latent_channels",
    "norm_num_groups",
    "sample_size",
    "scaling_factor",
    "shift_factor",
    "force_upcast",
    "use_quant_conv",
    "use_post_quant_conv",
    "mid_block_add_attention",
)


class AutoencoderKL(_DiffusersAutoencoderKL):
    def __init__(self, config: VAEConfig, **kwargs: Any) -> None:
        self.fastvideo_config = config
        arch = config.arch_config
        init_args: dict[str, Any] = {name: getattr(arch, name) for name in _PASSTHROUGH_FIELDS}
        for name in _TUPLE_FIELDS:
            val = getattr(arch, name)
            init_args[name] = tuple(val) if isinstance(val, list) else val
        init_args.update(kwargs)
        super().__init__(**init_args)
