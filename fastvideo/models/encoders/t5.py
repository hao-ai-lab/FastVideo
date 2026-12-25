# SPDX-License-Identifier: Apache-2.0
# Adapted from transformers: https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/t5/modeling_t5.py

# Derived from T5 implementation posted on HuggingFace; license below:
#
# coding=utf-8
# Copyright 2018 Mesh TensorFlow authors, T5 Authors and HuggingFace Inc. team.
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
"""PyTorch T5 & UMT5 model."""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from fastvideo.configs.models.encoders import BaseEncoderOutput, T5Config
from fastvideo.distributed import get_tp_rank, get_tp_world_size
from fastvideo.layers.activation import get_act_fn
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from fastvideo.layers.quantization import QuantizationConfig
from fastvideo.layers.vocab_parallel_embedding import VocabParallelEmbedding
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.loader.weight_utils import default_weight_loader


class AttentionType:
    """Attention type. Use string to be compatible with `torch.compile`."""

    # Decoder attention between previous layer Q/K/V
    DECODER = "decoder"
    # Encoder attention between previous layer Q/K/V for encoder-decoder
    ENCODER = "encoder"
    # Encoder attention between previous layer Q/K/V
    ENCODER_ONLY = "encoder_only"
    # Attention between dec. Q and enc. K/V for encoder-decoder
    ENCODER_DECODER = "encoder_decoder"


@dataclass
class AttentionMetadata:
    attn_bias: torch.Tensor


class T5DenseActDense(nn.Module):

    def __init__(self, config: T5Config, quant_config: QuantizationConfig | None = None):
        super().__init__()
        self.wi = MergedColumnParallelLinear(config.d_model, [config.d_ff], bias=False)
        self.wo = RowParallelLinear(config.d_ff, config.d_model, bias=False, quant_config=quant_config)
        self.act = get_act_fn(config.dense_act_fn)

    def forward(self, hidden_states) -> torch.Tensor:
        return self.wo(self.act(self.wi(hidden_states)[0]))[0]


class T5DenseGatedActDense(nn.Module):

    def __init__(self, config: T5Config, quant_config: QuantizationConfig | None = None):
        super().__init__()
        self.wi_0 = MergedColumnParallelLinear(config.d_model, [config.d_ff], bias=False, quant_config=quant_config)
        self.wi_1 = MergedColumnParallelLinear(config.d_model, [config.d_ff], bias=False, quant_config=quant_config)
        # Should not run in fp16 unless mixed-precision is used,
        # see https://github.com/huggingface/transformers/issues/20287.
        self.wo = RowParallelLinear(config.d_ff, config.d_model, bias=False, quant_config=quant_config)
        self.act = get_act_fn(config.dense_act_fn)

    def forward(self, hidden_states) -> torch.Tensor:
        return self.wo(self.act(self.wi_0(hidden_states)[0]) * self.wi_1(hidden_states)[0])[0]


class T5LayerFF(nn.Module):

    def __init__(self, config: T5Config, quant_config: QuantizationConfig | None = None):
        super().__init__()
        dense_cls = T5DenseGatedActDense if config.is_gated_act else T5DenseActDense
        self.DenseReluDense = dense_cls(config, quant_config=quant_config)
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)

    def forward(self, hidden_states) -> torch.Tensor:
        return hidden_states + self.DenseReluDense(self.layer_norm(hidden_states))


# T5 has attn_bias and does not use softmax scaling
class T5MultiHeadAttention(nn.Module):

    def forward(self, q, k, v, attn_bias=None):
        b, _, n, c = q.shape
        attn = torch.einsum("binc,bjnc->bnij", q, k)
        if attn_bias is not None:
            # In place, so attn keeps its dtype when the bias has a wider one.
            attn += attn_bias
        attn = F.softmax(attn.float(), dim=-1).type_as(attn)
        return torch.einsum("bnij,bjnc->binc", attn, v).reshape(b, -1, n * c)


class T5Attention(nn.Module):

    def __init__(
        self,
        config: T5Config,
        attn_type: str,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.attn_type = attn_type
        # Cross-attention has no relative pos encoding anyway
        self.is_decoder = attn_type == AttentionType.DECODER
        self.has_relative_attention_bias = has_relative_attention_bias
        self.relative_attention_num_buckets = config.relative_attention_num_buckets
        self.relative_attention_max_distance = config.relative_attention_max_distance
        self.d_model = config.d_model
        self.key_value_proj_dim = config.d_kv
        # No GQA in t5.
        self.total_num_heads = self.total_num_kv_heads = config.num_heads

        # Partition heads across multiple tensor parallel GPUs.
        tp_world_size = get_tp_world_size()
        assert config.num_heads % tp_world_size == 0
        self.n_heads = config.num_heads // tp_world_size
        self.inner_dim = self.n_heads * self.key_value_proj_dim

        self.qkv_proj = QKVParallelLinear(
            self.d_model,
            self.key_value_proj_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.attn = T5MultiHeadAttention()
        if self.has_relative_attention_bias:
            self.relative_attention_bias = VocabParallelEmbedding(
                self.relative_attention_num_buckets,
                self.total_num_heads,
                org_num_embeddings=self.relative_attention_num_buckets,
                padding_size=self.relative_attention_num_buckets,
                quant_config=quant_config,
            )
        self.o = RowParallelLinear(
            self.total_num_heads * self.key_value_proj_dim,
            self.d_model,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

    @staticmethod
    def _relative_position_bucket(relative_position,
                                  bidirectional=True,
                                  num_buckets=32,
                                  max_distance=128) -> torch.Tensor:
        """
        Adapted from Mesh Tensorflow:
        https://github.com/tensorflow/mesh/blob/0cb87fe07da627bf0b7e60475d59f95ed6b5be3d/mesh_tensorflow/transformer/transformer_layers.py#L593
        Translate relative position (memory_position - query_position) to a
        bucket number in [0, num_buckets). If bidirectional=False, positive
        relative positions are invalid. Small distances get exact buckets,
        larger ones logarithmic buckets, and everything at or beyond
        max_distance shares one bucket.
        """  # noqa: E501
        relative_buckets = 0
        if bidirectional:
            num_buckets //= 2
            relative_buckets += (relative_position > 0).to(torch.long) * num_buckets
            relative_position = torch.abs(relative_position)
        else:
            relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))

        # Half of the buckets are for exact increments in positions, the other
        # half for logarithmically bigger bins in positions up to max_distance.
        max_exact = num_buckets // 2
        relative_position_if_large = max_exact + (torch.log(relative_position.float() / max_exact) /
                                                  math.log(max_distance / max_exact) *
                                                  (num_buckets - max_exact)).to(torch.long)
        relative_position_if_large = torch.min(
            relative_position_if_large,
            torch.full_like(relative_position_if_large, num_buckets - 1),
        )
        relative_buckets += torch.where(relative_position < max_exact, relative_position, relative_position_if_large)
        return relative_buckets

    def compute_bias(self, query_length, key_length, device=None) -> torch.Tensor:
        """Compute binned relative position bias"""
        if device is None:
            device = self.relative_attention_bias.weight.device
        context_position = torch.arange(query_length, dtype=torch.long, device=device)[:, None]
        memory_position = torch.arange(key_length, dtype=torch.long, device=device)[None, :]
        relative_position_bucket = self._relative_position_bucket(
            memory_position - context_position,
            bidirectional=(not self.is_decoder),
            num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance,
        )
        # (query_length, key_length, num_heads) -> (1, num_heads, query_length, key_length)
        return self.relative_attention_bias(relative_position_bucket).permute([2, 0, 1]).unsqueeze(0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        bs, seq_len, _ = hidden_states.shape
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = (x.reshape(bs, seq_len, self.n_heads, self.key_value_proj_dim)
                   for x in qkv.split(self.inner_dim, dim=-1))

        assert attn_metadata is not None
        attn_bias = attn_metadata.attn_bias
        # Not compatible with CP here (as all encoder-decoder models),
        # as it assumes homogeneous batch (prefills or decodes).
        if self.has_relative_attention_bias:
            # The bias term is computed on longest sequence in batch. Biases
            # for shorter sequences are slices of the longest.
            assert self.attn_type == AttentionType.ENCODER
            attn_bias = self.compute_bias(seq_len, seq_len).repeat(bs, 1, 1, 1)
            attn_metadata.attn_bias = attn_bias
        else:
            # Encoder/Decoder Self-Attention Layer, attn bias already cached.
            assert attn_bias is not None

        from fastvideo.platforms import current_platform

        if attention_mask is not None:
            attention_mask = (attention_mask.view(bs, 1, 1, -1)
                              if attention_mask.ndim == 2 else attention_mask.unsqueeze(1))
            mask_val = (-1e4 if current_platform.is_mps() else torch.finfo(q.dtype).min)
            attn_bias.masked_fill_(attention_mask == 0, mask_val)

        if get_tp_world_size() > 1:
            rank = get_tp_rank()
            attn_bias = attn_bias[:, rank * self.n_heads:(rank + 1) * self.n_heads, :, :]
        return self.o(self.attn(q, k, v, attn_bias))[0]


class T5LayerSelfAttention(nn.Module):

    def __init__(
        self,
        config,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.SelfAttention = T5Attention(
            config,
            AttentionType.DECODER if "decoder" in prefix else AttentionType.ENCODER,
            has_relative_attention_bias=has_relative_attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.SelfAttention",
        )
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        return hidden_states + self.SelfAttention(
            hidden_states=self.layer_norm(hidden_states),
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )


class T5LayerCrossAttention(nn.Module):

    def __init__(self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""):
        super().__init__()
        self.EncDecAttention = T5Attention(
            config,
            AttentionType.ENCODER_DECODER,
            has_relative_attention_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.EncDecAttention",
        )
        self.layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)

    def forward(self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata | None = None) -> torch.Tensor:
        return hidden_states + self.EncDecAttention(
            hidden_states=self.layer_norm(hidden_states),
            attn_metadata=attn_metadata,
        )


class T5Block(nn.Module):

    def __init__(
        self,
        config: T5Config,
        is_decoder: bool,
        has_relative_attention_bias=False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.is_decoder = is_decoder
        self.layer = nn.ModuleList()
        self.layer.append(
            T5LayerSelfAttention(
                config,
                has_relative_attention_bias=has_relative_attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            ))
        if self.is_decoder:
            self.layer.append(T5LayerCrossAttention(config, quant_config=quant_config, prefix=f"{prefix}.cross_attn"))
        self.layer.append(T5LayerFF(config, quant_config=quant_config))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        hidden_states = self.layer[0](
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            attn_metadata=attn_metadata,
        )
        if self.is_decoder:
            hidden_states = self.layer[1](hidden_states=hidden_states, attn_metadata=attn_metadata)
        return self.layer[-1](hidden_states)


class T5Stack(nn.Module):

    def __init__(
        self,
        config: T5Config,
        is_decoder: bool,
        n_layers: int,
        embed_tokens=None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_umt5: bool = False,
    ):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.is_umt5 = is_umt5
        # In T5 only the first block has relative positional encoding, in UMT5 every block has.
        self.block = nn.ModuleList([
            T5Block(
                config,
                is_decoder=is_decoder,
                has_relative_attention_bias=is_umt5 or i == 0,
                quant_config=quant_config,
                prefix=f"{prefix}.blocks.{i}",
            ) for i in range(n_layers)
        ])
        self.final_layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_epsilon)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for block in self.block:
            hidden_states = block(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                attn_metadata=attn_metadata,
            )
        return self.final_layer_norm(hidden_states)


class _T5EncoderBase(TextEncoder):
    _is_umt5: bool

    def __init__(self, config: T5Config, prefix: str = ""):
        super().__init__(config)

        self.shared = VocabParallelEmbedding(
            config.vocab_size,
            config.d_model,
            org_num_embeddings=config.vocab_size,
        )
        self.encoder = T5Stack(
            config,
            False,
            config.num_layers,
            self.shared,
            quant_config=config.quant_config,
            prefix=f"{prefix}.encoder",
            is_umt5=self._is_umt5,
        )

    def get_input_embeddings(self):
        return self.shared

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseEncoderOutput:
        hidden_states = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            attn_metadata=AttentionMetadata(None),
        )
        return BaseEncoderOutput(last_hidden_state=hidden_states, attention_mask=attention_mask)

    def _qkv_mapping(self) -> Iterable[tuple[str, str, str]]:
        return self.config.arch_config.stacked_params_mapping

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "decoder" in name or "lm_head" in name:
                continue
            for param_name, weight_name, shard_id in self._qkv_mapping():
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name in params_dict:
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    break
            else:
                # Skip unknown names, such as the extra bias of GPTQ models.
                if name not in params_dict:
                    continue
                param = params_dict[name]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class T5EncoderModel(_T5EncoderBase):
    _is_umt5 = False

    def _qkv_mapping(self) -> Iterable[tuple[str, str, str]]:
        return ((".qkv_proj", ".q", "q"), (".qkv_proj", ".k", "k"), (".qkv_proj", ".v", "v"))


class UMT5EncoderModel(_T5EncoderBase):
    _is_umt5 = True


# Entry point for model registry
EntryClass = [UMT5EncoderModel, T5EncoderModel]
