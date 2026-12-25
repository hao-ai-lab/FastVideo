# Copyright 2025 The Hunyuan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

import torch
import torch.nn as nn

from fastvideo.configs.models.dits import HunyuanVideo15Config
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_shard,
)
from fastvideo.distributed.parallel_state import get_sp_world_size
from fastvideo.layers.rotary_embedding import get_rotary_pos_embed
from fastvideo.layers.visual_embedding import PatchEmbed, TimestepEmbedder, unpatchify
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.hunyuanvideo import (  # noqa: F401 (re-exported: 1.5 shares these layers)
    FinalLayer, HunyuanRMSNorm, IndividualTokenRefinerBlock, MMDoubleStreamBlock,
)
from fastvideo.models.dits.hunyuanvideo import SingleTokenRefiner as _HunyuanSingleTokenRefiner


class HunyuanVideo15TimeEmbedding(nn.Module):
    r"""
    Time embedding for HunyuanVideo 1.5.

    Supports standard timestep embedding and optional reference timestep embedding for MeanFlow-based super-resolution
    models.
    """

    def __init__(self, embedding_dim: int, use_meanflow: bool = False):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(hidden_size=embedding_dim)
        self.use_meanflow = use_meanflow
        self.time_proj_r = None
        self.timestep_embedder_r = TimestepEmbedder(hidden_size=embedding_dim) if use_meanflow else None

    def forward(self, timestep: torch.Tensor, timestep_r: torch.Tensor | None = None) -> torch.Tensor:
        timesteps_emb = self.timestep_embedder(timestep)
        if timestep_r is not None:
            timesteps_emb = timesteps_emb + self.timestep_embedder_r(timestep_r)
        return timesteps_emb


class HunyuanVideo15ByT5TextProjection(nn.Module):

    def __init__(self, in_features: int, hidden_size: int, out_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.linear_1 = nn.Linear(in_features, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.linear_3 = nn.Linear(hidden_size, out_features)
        self.act_fn = nn.GELU()

    def forward(self, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act_fn(self.linear_1(self.norm(encoder_hidden_states)))
        return self.linear_3(self.act_fn(self.linear_2(hidden_states)))


class HunyuanVideo15ImageProjection(nn.Module):

    def __init__(self, in_channels: int, hidden_size: int):
        super().__init__()
        self.norm_in = nn.LayerNorm(in_channels)
        self.linear_1 = nn.Linear(in_channels, in_channels)
        self.act_fn = nn.GELU()
        self.linear_2 = nn.Linear(in_channels, hidden_size)
        self.norm_out = nn.LayerNorm(hidden_size)

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        return self.norm_out(self.linear_2(self.act_fn(self.linear_1(self.norm_in(image_embeds)))))


class HunyuanVideo15Transformer3DModel(BaseDiT):
    r"""
    A Transformer model for video-like data used in [HunyuanVideo1.5](https://huggingface.co/tencent/HunyuanVideo1.5).
    """

    # shard single stream, double stream blocks, and refiner_blocks
    _fsdp_shard_conditions = HunyuanVideo15Config()._fsdp_shard_conditions
    _compile_conditions = HunyuanVideo15Config()._compile_conditions
    _supported_attention_backends = HunyuanVideo15Config()._supported_attention_backends
    param_names_mapping = HunyuanVideo15Config().param_names_mapping
    reverse_param_names_mapping = HunyuanVideo15Config().reverse_param_names_mapping
    lora_param_names_mapping = HunyuanVideo15Config().lora_param_names_mapping

    def __init__(self, config: HunyuanVideo15Config, hf_config: dict[str, Any]) -> None:
        super().__init__(config=config, hf_config=hf_config)

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_channels_latents = config.num_channels_latents
        self.out_channels = config.out_channels or config.in_channels
        self.patch_size = (config.patch_size_t, config.patch_size, config.patch_size)

        self.img_in = PatchEmbed(self.patch_size,
                                 config.in_channels,
                                 self.hidden_size,
                                 prefix=f"{config.prefix}.img_in")
        self.image_embedder = HunyuanVideo15ImageProjection(config.image_embed_dim, self.hidden_size)
        self.txt_in = SingleTokenRefiner(config.text_embed_dim,
                                         self.hidden_size,
                                         config.num_attention_heads,
                                         depth=config.num_refiner_layers,
                                         dtype=None,
                                         prefix=f"{config.prefix}.txt_in")
        self.txt_in_2 = HunyuanVideo15ByT5TextProjection(config.text_embed_2_dim, 2048, self.hidden_size)
        self.time_in = HunyuanVideo15TimeEmbedding(self.hidden_size, use_meanflow=config.use_meanflow)
        self.cond_type_embed = nn.Embedding(3, self.hidden_size)

        self.double_blocks = nn.ModuleList([
            MMDoubleStreamBlock(hidden_size=self.hidden_size,
                                num_attention_heads=config.num_attention_heads,
                                mlp_ratio=config.mlp_ratio,
                                dtype=None,
                                supported_attention_backends=self._supported_attention_backends,
                                prefix=f"{config.prefix}.double_blocks.{i}") for i in range(config.num_layers)
        ])
        self.final_layer = FinalLayer(self.hidden_size,
                                      self.patch_size,
                                      self.out_channels,
                                      prefix=f"{config.prefix}.final_layer")

        self.gradient_checkpointing = False
        self.__post_init__()

    def _rope_freqs(self, grid: tuple[int, int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        freqs_cos, freqs_sin = get_rotary_pos_embed(grid, self.hidden_size, self.num_attention_heads,
                                                    self.config.rope_axes_dim, self.config.rope_theta)
        return freqs_cos.to(device), freqs_sin.to(device)

    def _add_cond_type(self, tokens: torch.Tensor, cond_type: int) -> torch.Tensor:
        """Mark (B, L, D) condition tokens as 0 (text), 1 (byt5 text) or 2 (image)."""
        return tokens + self.cond_type_embed(torch.full_like(tokens[:, :, 0], cond_type, dtype=torch.long))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: list[torch.Tensor],
        guidance: torch.Tensor | None = None,
        timestep_r: torch.LongTensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
    ):
        image_embeds = encoder_hidden_states_image[0]
        text, text_2 = encoder_hidden_states
        _, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        grid = (num_frames // p_t, height // p_h, width // p_w)

        freqs_cis = self._rope_freqs(grid, hidden_states.device)
        temb = self.time_in(timestep, timestep_r=timestep_r)
        hidden_states, original_seq_len = sequence_model_parallel_shard(self.img_in(hidden_states), dim=1)

        text = self._add_cond_type(self.txt_in(text, timestep), 0)
        text_2 = self._add_cond_type(self.txt_in_2(text_2), 1)
        image = self._add_cond_type(self.image_embedder(image_embeds), 2)
        # All-zero image embeddings mean text-to-video: no image tokens
        is_t2v = torch.all(image_embeds == 0)
        encoder_hidden_states = torch.cat([text_2, text] if is_t2v else [image, text_2, text], dim=1)

        for block in self.double_blocks:
            block_args = (hidden_states, encoder_hidden_states, temb, freqs_cis, original_seq_len)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states, encoder_hidden_states = self._gradient_checkpointing_func(block, *block_args)
            else:
                hidden_states, encoder_hidden_states = block(*block_args)

        if get_sp_world_size() > 1:
            hidden_states = hidden_states.contiguous()
        hidden_states = sequence_model_parallel_all_gather_with_unpad(hidden_states, original_seq_len, dim=1)
        return unpatchify(self.final_layer(hidden_states, temb), *grid, self.patch_size, self.out_channels)


class SingleTokenRefiner(_HunyuanSingleTokenRefiner):
    """
    A token refiner that processes text embeddings with attention to improve
    their representation for cross-attention with image features.
    """

    def __init__(
        self,
        in_channels,
        hidden_size,
        num_attention_heads,
        depth=2,
        qkv_bias=True,
        dtype=None,
        prefix: str = "",
    ) -> None:
        super().__init__(in_channels, hidden_size, num_attention_heads, depth, qkv_bias, dtype, prefix)
        # A plain nn.Linear, unlike HunyuanVideo 1.0
        self.input_embedder = nn.Linear(in_channels, hidden_size, bias=True)

    def forward(self, x, t, mask=None):
        if mask is None:
            pooled = x.mean(dim=1)
        else:
            mask_float = mask.float().unsqueeze(-1)  # [B, L, 1]
            pooled = (x * mask_float).sum(dim=1) / mask_float.sum(dim=1)
        c = self.t_embedder(t) + self.c_embedder(pooled)
        x = self.input_embedder(x)
        for block in self.refiner_blocks:
            x = block(x, c, mask=mask)
        return x


# Entry point for model registry
EntryClass = HunyuanVideo15Transformer3DModel
