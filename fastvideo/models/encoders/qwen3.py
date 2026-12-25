# SPDX-License-Identifier: Apache-2.0
# Ported from SGLang: python/sglang/multimodal_gen/runtime/models/encoders/qwen3.py
"""Qwen3 causal LM text encoder for FastVideo diffusion models (e.g. Flux2 Klein)."""
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastvideo.attention import LocalAttention
from fastvideo.configs.models.encoders import BaseEncoderOutput
from fastvideo.configs.models.encoders.qwen3 import Qwen3TextConfig
from fastvideo.distributed import get_tp_world_size
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.layers.linear import QKVParallelLinear, RowParallelLinear
from fastvideo.layers.rotary_embedding import get_rope
from fastvideo.layers.vocab_parallel_embedding import VocabParallelEmbedding
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.encoders.llama import LlamaMLP, partition_heads
from fastvideo.models.loader.weight_utils import default_weight_loader, maybe_remap_kv_scale_name


class Qwen3MLP(LlamaMLP):
    def __init__(self, hidden_size, intermediate_size, hidden_act, quant_config=None, bias=False, prefix=""):
        super().__init__(hidden_size, intermediate_size, "silu", quant_config, bias, prefix)
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Only silu is supported.")


class Qwen3Attention(nn.Module):
    """LLaMA attention plus an RMSNorm on Q and K before RoPE."""

    def __init__(self, config, hidden_size, num_heads, num_kv_heads, rope_theta=1000000.0, rope_scaling=None,
                 max_position_embeddings=40960, quant_config=None, bias=False, prefix=""):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads, self.total_num_kv_heads = num_heads, num_kv_heads
        self.num_heads, self.num_kv_heads = partition_heads(num_heads, num_kv_heads, get_tp_world_size())
        self.head_dim = self.rotary_dim = getattr(config, "head_dim", hidden_size // num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, num_heads, num_kv_heads, bias=bias,
                                          quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
        self.o_proj = RowParallelLinear(num_heads * self.head_dim, hidden_size, bias=bias, quant_config=quant_config,
                                        prefix=f"{prefix}.o_proj")
        rms_norm_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.rotary_emb = get_rope(self.head_dim, rotary_dim=self.rotary_dim, max_position=max_position_embeddings,
                                   base=int(rope_theta), rope_scaling=rope_scaling, is_neox_style=True)
        self.attn = LocalAttention(self.num_heads, self.head_dim, self.num_kv_heads, softmax_scale=self.scaling,
                                   causal=True, supported_attention_backends=config._supported_attention_backends)

    def _split_and_norm_qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project to normed Q, normed K and V, each shaped [batch, seq, heads, head_dim]."""
        q, k, v = self.qkv_proj(hidden_states)[0].split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        batch_size, seq_len = q.shape[:2]
        return (
            self.q_norm(q.reshape(batch_size, seq_len, self.num_heads, self.head_dim)),
            self.k_norm(k.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)),
            v.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim),
        )

    def forward(self, positions, hidden_states, attention_mask=None):
        q, k, v = self._split_and_norm_qkv(hidden_states)
        batch_size, seq_len = q.shape[:2]
        q, k = self.rotary_emb(positions, q.reshape(batch_size, seq_len, -1), k.reshape(batch_size, seq_len, -1))
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        if attention_mask is None:
            attn_output = self.attn(q, k, v)
        else:
            causal_mask = torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool).tril()
            key_mask = attention_mask.to(device=q.device, dtype=torch.bool)
            attn_output = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=causal_mask[None, None, :, :] & key_mask[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
                scale=self.scaling,
                enable_gqa=self.num_heads != self.num_kv_heads,
            ).transpose(1, 2)
        return self.o_proj(attn_output.reshape(batch_size, seq_len, -1))[0]


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3Attention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(config, "num_key_value_heads", config.num_attention_heads),
            rope_theta=getattr(config, "rope_theta", 1000000.0),
            rope_scaling=getattr(config, "rope_scaling", None),
            max_position_embeddings=getattr(config, "max_position_embeddings", 40960),
            quant_config=quant_config,
            bias=getattr(config, "attention_bias", False),
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Qwen3MLP(self.hidden_size, config.intermediate_size, config.hidden_act, quant_config,
                            getattr(config, "mlp_bias", False), f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual, attention_mask=None):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states, attention_mask=attention_mask)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class Qwen3ForCausalLM(TextEncoder):
    """Qwen3 body for text encoding in diffusion models (Flux2 Klein reads hidden states of layers 9, 18, 27)."""

    supports_hf_from_pretrained = True

    def __init__(self, config: Qwen3TextConfig) -> None:
        super().__init__(config)
        self._build(config)

    def _make_layer(self, config, prefix: str) -> nn.Module:
        return Qwen3DecoderLayer(config, self.quant_config, prefix)

    def _build(self, config) -> None:
        self.quant_config = getattr(config, "quant_config", None)
        lora_config = getattr(config, "lora_config", None)
        lora_vocab = 0
        if lora_config is not None:
            lora_vocab = getattr(lora_config, "lora_extra_vocab_size", 1) * getattr(lora_config, "max_loras", 1)
        self.vocab_size = config.vocab_size + lora_vocab
        self.org_vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size,
                                                   org_num_embeddings=config.vocab_size,
                                                   quant_config=self.quant_config)
        self.layers = nn.ModuleList(
            self._make_layer(config, f"{config.prefix}.layers.{i}") for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @classmethod
    def from_pretrained_local(cls, model_path: str, model_config: Qwen3TextConfig, dtype: torch.dtype,
                              device: torch.device) -> nn.Module:
        from transformers import AutoModel

        # FastVideo uses Qwen3 only as a text encoder. Loading the body avoids
        # materializing an unused LM head and full-vocabulary logits, including
        # for checkpoints whose metadata names Qwen3ForCausalLM.
        return AutoModel.from_pretrained(model_path, local_files_only=True, dtype=dtype,
                                         low_cpu_mem_usage=True).eval().to(device)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None,
                output_hidden_states=None, **kwargs: Any) -> BaseEncoderOutput:
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.get_input_embeddings(input_ids)
        if position_ids is None:
            # Expand to [batch_size, seq_len]: the rotary layer flattens
            # positions to ``num_tokens`` and reshapes q/k to
            # ``(num_tokens, -1, head_dim)``. A bare [1, seq_len] only matches
            # ``num_tokens`` when batch_size == 1; for batched inputs it folds
            # the batch dim into the head dim and misaligns RoPE. Expanding to
            # ``batch_size * seq_len`` tokens keeps the layout correct.
            position_ids = torch.arange(0, hidden_states.shape[1], device=hidden_states.device,
                                        dtype=torch.long).unsqueeze(0).expand(hidden_states.shape[0], -1)

        residual = None
        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if all_hidden_states is not None:
                all_hidden_states += (hidden_states if residual is None else hidden_states + residual, )
            hidden_states, residual = layer(position_ids, hidden_states, residual, attention_mask=attention_mask)
        hidden_states, _ = self.norm(hidden_states, residual)
        if all_hidden_states is not None:
            all_hidden_states += (hidden_states, )
        return BaseEncoderOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        stacked_params_mapping = self.config.arch_config.stacked_params_mapping
        # A fused destination is initialized either by one already-fused tensor
        # or after every split source projection has been loaded. Include
        # auxiliary quantization parameters (for example scale_weight) rather
        # than limiting completeness checks to weight/bias tensors.
        expected_stacked_shards = {(name, shard_id)
                                   for name in params_dict
                                   for param_name, _, shard_id in stacked_params_mapping if param_name in name}
        fused_param_names = {name for name, _ in expected_stacked_shards}
        loaded_stacked_shards: set[tuple[str, str | int]] = set()
        loaded_fused_params: set[str] = set()

        for name, loaded_weight in weights:
            name = name.removeprefix("model.")
            if any(key in name for key in ("rotary_emb.inv_freq", "rotary_emb.cos_cached", "rotary_emb.sin_cached")):
                continue
            if "scale" in name:
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue

            split = next((entry for entry in stacked_params_mapping if entry[1] in name), None)
            if split is not None:
                param_name, weight_name, shard_id = split
                name = name.replace(weight_name, param_name)
                if name in params_dict:
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(name)
                    loaded_stacked_shards.add((name, shard_id))
                continue
            if name not in params_dict:
                continue

            param = params_dict[name]
            if name in fused_param_names and name.endswith(".scale_weight"):
                # Merged scale loaders interpret a missing shard id as shard 0.
                # An exact fused key is already a complete vector, so copy it
                # atomically and retain the default loader's shape validation.
                default_weight_loader(param, loaded_weight)
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add(name)
            if name in fused_param_names:
                loaded_fused_params.add(name)

        missing_stacked_shards = {shard for shard in expected_stacked_shards
                                  if shard[0] not in loaded_fused_params} - loaded_stacked_shards
        if missing_stacked_shards:
            formatted_missing = ", ".join(
                f"{name}[{shard_id}]"
                for name, shard_id in sorted(missing_stacked_shards, key=lambda item: (item[0], str(item[1]))))
            raise ValueError(f"Missing required stacked checkpoint shards: {formatted_missing}")
        return loaded_params


EntryClass = Qwen3ForCausalLM
