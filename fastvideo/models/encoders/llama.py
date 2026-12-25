# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/models/llama.py

# Adapted from
# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
"""Inference-only LLaMA model compatible with HuggingFace weights."""
from collections.abc import Iterable, Sequence

import torch
from torch import nn

from fastvideo.attention import LocalAttention
from fastvideo.configs.models.encoders import BaseEncoderOutput, LlamaConfig
from fastvideo.distributed import get_tp_world_size
from fastvideo.layers.activation import SiluAndMul
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from fastvideo.layers.rotary_embedding import get_rope
from fastvideo.layers.vocab_parallel_embedding import VocabParallelEmbedding
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.loader.weight_utils import default_weight_loader, maybe_remap_kv_scale_name


def partition_heads(total_num_heads: int, total_num_kv_heads: int, tp_size: int) -> tuple[int, int]:
    """Return the query and KV heads held by one tensor-parallel rank."""
    assert total_num_heads % tp_size == 0
    if total_num_kv_heads >= tp_size:
        # Partition the KV heads across the tensor parallel GPUs.
        assert total_num_kv_heads % tp_size == 0
    else:
        # Fewer KV heads than GPUs, so the KV heads are replicated.
        assert tp_size % total_num_kv_heads == 0
    return total_num_heads // tp_size, max(1, total_num_kv_heads // tp_size)


def load_stacked_or_direct_weight(params_dict: dict[str, nn.Parameter], name: str, loaded_weight: torch.Tensor,
                                  stacked_params_mapping: Sequence[tuple[str, str, str | int]]) -> str | None:
    """Load one checkpoint tensor, fusing split projections such as q/k/v into their stacked parameter.

    Returns the name of the parameter that was written, or None if the model has no such parameter
    (for example the extra bias of GPTQ models).
    """
    for param_name, weight_name, shard_id in stacked_params_mapping:
        if weight_name not in name:
            continue
        name = name.replace(weight_name, param_name)
        if name in params_dict:
            param = params_dict[name]
            param.weight_loader(param, loaded_weight, shard_id)
            return name
    if name not in params_dict:
        return None
    param = params_dict[name]
    getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
    return name


class LlamaMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_act, quant_config=None, bias=False, prefix=""):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2, bias=bias,
                                                       quant_config=quant_config, prefix=f"{prefix}.gate_up_proj")
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=bias, quant_config=quant_config,
                                           prefix=f"{prefix}.down_proj")
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported for now.")
        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)[0]))[0]


class LlamaAttention(nn.Module):
    def __init__(self, config, hidden_size, num_heads, num_kv_heads, rope_theta=10000, rope_scaling=None,
                 max_position_embeddings=8192, quant_config=None, bias=False, bias_o_proj=False, prefix=""):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads, self.total_num_kv_heads = num_heads, num_kv_heads
        self.num_heads, self.num_kv_heads = partition_heads(num_heads, num_kv_heads, get_tp_world_size())
        # MistralConfig has an optional head_dim introduced by Mistral-Nemo
        self.head_dim = getattr(config, "head_dim", hidden_size // num_heads)
        # Phi models introduced a partial_rotary_factor parameter in the config
        self.rotary_dim = int(getattr(config, "partial_rotary_factor", 1) * self.head_dim)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, num_heads, num_kv_heads, bias=bias,
                                          quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
        self.o_proj = RowParallelLinear(num_heads * self.head_dim, hidden_size, bias=bias_o_proj,
                                        quant_config=quant_config, prefix=f"{prefix}.o_proj")

        is_gguf = quant_config and hasattr(quant_config, "get_name") and quant_config.get_name() == "gguf"
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.rotary_dim,
            max_position=max_position_embeddings,
            base=int(rope_theta),
            rope_scaling=rope_scaling,
            is_neox_style=not (is_gguf and config.model_type == "llama"),
        )
        self.attn = LocalAttention(self.num_heads, self.head_dim, self.num_kv_heads, softmax_scale=self.scaling,
                                   causal=True, supported_attention_backends=config._supported_attention_backends)

    def forward(self, positions, hidden_states):
        q, k, v = self.qkv_proj(hidden_states)[0].split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        batch_size, seq_len = q.shape[:2]
        attn_output = self.attn(
            q.reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            k.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim),
            v.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim),
        )
        return self.o_proj(attn_output.reshape(batch_size, seq_len, self.q_size))[0]


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling is not None and getattr(config, "original_max_position_embeddings", None):
            rope_scaling["original_max_position_embeddings"] = config.original_max_position_embeddings
        # Support abacusai/Smaug-72B-v0.1 with attention_bias
        # Support internlm/internlm-7b with bias
        bias_o_proj = getattr(config, "attention_bias", False) or getattr(config, "bias", False)
        self.self_attn = LlamaAttention(
            config,
            self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(config, "num_key_value_heads", config.num_attention_heads),
            rope_theta=getattr(config, "rope_theta", 10000),
            rope_scaling=rope_scaling,
            max_position_embeddings=getattr(config, "max_position_embeddings", 8192),
            quant_config=quant_config,
            # support internlm/internlm3-8b with qkv_bias
            bias=getattr(config, "qkv_bias", bias_o_proj),
            bias_o_proj=bias_o_proj,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = LlamaMLP(self.hidden_size, config.intermediate_size, config.hidden_act, quant_config,
                            getattr(config, "mlp_bias", False), f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class LlamaModel(TextEncoder):
    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.config = config
        self.quant_config = config.quant_config
        lora_vocab = 0
        if config.lora_config is not None:
            lora_vocab = (getattr(config.lora_config, "lora_extra_vocab_size", 1) *
                          getattr(config.lora_config, "max_loras", 1))
        self.vocab_size = config.vocab_size + lora_vocab
        self.org_vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size,
                                                   org_num_embeddings=config.vocab_size,
                                                   quant_config=config.quant_config)
        self.layers = nn.ModuleList(
            LlamaDecoderLayer(config, config.quant_config, f"{config.prefix}.layers.{i}")
            for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, position_ids=None, attention_mask=None, inputs_embeds=None, output_hidden_states=None,
                **kwargs) -> BaseEncoderOutput:
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        hidden_states = inputs_embeds if inputs_embeds is not None else self.get_input_embeddings(input_ids)
        if position_ids is None:
            position_ids = torch.arange(0, hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)

        residual = None
        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if all_hidden_states is not None:
                all_hidden_states += (hidden_states if residual is None else hidden_states + residual, )
            hidden_states, residual = layer(position_ids, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        if all_hidden_states is not None:
            all_hidden_states += (hidden_states, )
        return BaseEncoderOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # Models trained using ColossalAI may include the cos/sin caches in the checkpoint. Skip them.
            if any(key in name for key in ("rotary_emb.inv_freq", "rotary_emb.cos_cached", "rotary_emb.sin_cached")):
                continue
            if "scale" in name:
                # Remapping the name of FP8 kv-scale.
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
            loaded_name = load_stacked_or_direct_weight(params_dict, name, loaded_weight,
                                                        self.config.arch_config.stacked_params_mapping)
            if loaded_name is not None:
                loaded_params.add(loaded_name)
        return loaded_params


# Entry point for model registry
EntryClass = LlamaModel
