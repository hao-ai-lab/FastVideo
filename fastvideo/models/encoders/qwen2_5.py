# SPDX-License-Identifier: Apache-2.0
# Adapted from transformers: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.configs.models.encoders import BaseEncoderOutput, Qwen2_5_VLConfig
from fastvideo.distributed import get_tp_world_size
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import QKVParallelLinear, RowParallelLinear
from fastvideo.layers.vocab_parallel_embedding import VocabParallelEmbedding
from fastvideo.logger import init_logger
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.encoders.llama import LlamaMLP, load_stacked_or_direct_weight, partition_heads
from fastvideo.models.mask_utils import sdpa_mask

logger = init_logger(__name__)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep) for (batch, kv_heads, seqlen, head_dim)."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def sdpa_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                           **kwargs) -> tuple[torch.Tensor, None]:
    if kwargs.get("output_attentions", False) or kwargs.get("head_mask") is not None:
        logger.warning_once("`sdpa` attention does not support `output_attentions=True` or `head_mask`."
                            " Please set your attention to `eager` if you want any of these features.")
    if hasattr(module, "num_key_value_groups"):
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)
    if attention_mask is not None and attention_mask.ndim == 4:
        attention_mask = attention_mask[:, :, :, :key.shape[-2]]
    if attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = attention_mask.bool()
    attn_output = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask, dropout_p=dropout,
                                                 scale=scaling, is_causal=is_causal)
    return attn_output.transpose(1, 2).contiguous(), None


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = [s * 2 for s in mrope_section]
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Qwen2_5_VLRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_type = config.rope_scaling.get("rope_type", "default")
        self.base = config.rope_theta
        self.attention_scaling = 1.0
        dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (self.base**(torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = inv_freq

    def forward(self, x, position_ids):
        # Qwen2_5_VL has different position ids for the temporal/height/width grids, hence the leading 3.
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq @ position_ids[:, :, None, :].float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen2_5_VLMLP(LlamaMLP):
    def __init__(self, config: Qwen2_5_VLConfig, quant_config=None, prefix=""):
        super().__init__(config.hidden_size, config.intermediate_size, "silu", quant_config, prefix=prefix)


class Qwen2_5_VLAttention(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.num_key_value_heads = self.total_num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.total_num_heads // self.num_key_value_heads
        self.head_dim = self.hidden_size // self.total_num_heads
        self.num_heads, self.num_kv_heads = partition_heads(self.total_num_heads, self.total_num_kv_heads,
                                                            get_tp_world_size())
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(self.hidden_size, self.head_dim, self.total_num_heads,
                                          self.total_num_kv_heads, bias=True, quant_config=quant_config,
                                          prefix=f"{prefix}.qkv_proj")
        self.o_proj = RowParallelLinear(self.total_num_heads * self.head_dim, self.hidden_size, bias=False,
                                        quant_config=quant_config, prefix=f"{prefix}.o_proj")
        self.layer_type = config.layer_types[layer_idx] if config.layer_types else "full_attention"
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None

    def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None,
                output_attentions=False):
        bsz, q_len, _ = hidden_states.size()
        q, k, v = self.qkv_proj(hidden_states)[0].split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.config.rope_scaling["mrope_section"])
        attn_output, _ = sdpa_attention_forward(self, q, k, v, attention_mask, dropout=self.config.attention_dropout,
                                                scaling=self.scaling, is_causal=False)
        return self.o_proj(attn_output.reshape(bsz, q_len, -1))[0]


class Qwen2_5_VLDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx, quant_config=None, prefix=""):
        super().__init__()
        self.self_attn = Qwen2_5_VLAttention(config, layer_idx, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen2_5_VLMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None,
                output_attentions=False):
        hidden_states = hidden_states + self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            output_attentions=output_attentions,
        )
        return (hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), )


class Qwen2_5_VLTextModel(TextEncoder):
    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size,
                                                   org_num_embeddings=config.vocab_size)
        self.layers = nn.ModuleList(
            Qwen2_5_VLDecoderLayer(config, i, prefix=f"{config.prefix}.layers.{i}")
            for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(config)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None,
                output_hidden_states=None, **kwargs) -> BaseEncoderOutput:
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        hidden_states = self.get_input_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        batch_size = hidden_states.shape[0]
        if position_ids is None:
            cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
            position_ids = cache_position.view(1, 1, -1).expand(3, batch_size, -1)
        mask_kwargs = {
            "batch_size": batch_size,
            "cache_position": cache_position,
            "kv_length": attention_mask.shape[-1],
            "kv_offset": 0,
            "attention_mask": attention_mask
        }
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states, )
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=sdpa_mask(**mask_kwargs),
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )[0]
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states, )
        return BaseEncoderOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            loaded_name = load_stacked_or_direct_weight(params_dict, name, loaded_weight,
                                                        self.config.stacked_params_mapping)
            if loaded_name is not None:
                loaded_params.add(loaded_name)
        return loaded_params


# Entry point for model registry
EntryClass = Qwen2_5_VLTextModel
