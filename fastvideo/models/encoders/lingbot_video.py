# SPDX-License-Identifier: Apache-2.0
"""Native LingBot-Video Qwen3-VL language model for text-only conditioning."""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastvideo.configs.models.encoders import BaseEncoderOutput
from fastvideo.layers.layernorm import RMSNorm
from fastvideo.models.encoders.base import TextEncoder
from fastvideo.models.encoders.qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3MLP


class LingBotVideoQwen3VLAttention(Qwen3Attention):
    """Qwen3-VL attention with the official masked repeat-K/V SDPA path."""

    def _apply_qwen3_vl_rope(self, positions: torch.Tensor, query: torch.Tensor,
                             key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply NeoX RoPE with Qwen3-VL's input-dtype multiply-add ordering."""
        flat_positions = positions.flatten()
        batch_size, sequence_length = query.shape[:2]
        if flat_positions.numel() == sequence_length:
            batch_size = 1
        cos_sin = self.rotary_emb.cos_sin_cache.index_select(0, flat_positions)
        cos, sin = [
            torch.cat((half, half), dim=-1).to(query.dtype).view(batch_size, sequence_length, 1, self.head_dim)
            for half in cos_sin.chunk(2, dim=-1)
        ]

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            first, second = tensor.chunk(2, dim=-1)
            return tensor * cos + torch.cat((-second, first), dim=-1) * sin

        return rotate(query), rotate(key)

    def forward(self, positions, hidden_states, attention_mask=None):
        query, key, value = self._split_and_norm_qkv(hidden_states)
        batch_size, sequence_length = query.shape[:2]
        query, key = self._apply_qwen3_vl_rope(positions, query, key)
        if attention_mask is None:
            sdpa_kwargs = {"is_causal": sequence_length > 1, "enable_gqa": self.num_heads != self.num_kv_heads}
        else:
            groups = self.num_heads // self.num_kv_heads
            key, value = [
                tensor[:, :, :, None, :].expand(-1, -1, -1, groups, -1).reshape(batch_size, sequence_length,
                                                                                self.num_heads, self.head_dim)
                for tensor in (key, value)
            ]
            causal_mask = torch.ones(sequence_length, sequence_length, device=query.device, dtype=torch.bool).tril()
            key_mask = attention_mask.to(device=query.device, dtype=torch.bool)
            sdpa_kwargs = {"attn_mask": causal_mask[None, None, :, :] & key_mask[:, None, None, :], "is_causal": False}
        attention_output = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2),
                                                          value.transpose(1, 2), dropout_p=0.0, scale=self.scaling,
                                                          **sdpa_kwargs).transpose(1, 2)
        return self.o_proj(attention_output.reshape(batch_size, sequence_length, -1))[0]


class LingBotVideoQwen3VLDecoderLayer(Qwen3DecoderLayer):
    """Qwen3-VL decoder layer with explicit official residual rounding order."""

    def __init__(self, config: Any, prefix: str) -> None:
        """Build the final Qwen3-VL attention once to avoid orphan parameters."""
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        quant_config = getattr(config, "quant_config", None)
        self.self_attn = LingBotVideoQwen3VLAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            bias=config.attention_bias,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Qwen3MLP(self.hidden_size, config.intermediate_size, config.hidden_act, quant_config,
                            getattr(config, "mlp_bias", False), f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, attention_mask=None):
        """Run attention and MLP with each residual sum rounded before normalization."""
        hidden_states = hidden_states + self.self_attn(positions, self.input_layernorm(hidden_states), attention_mask)
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class LingBotVideoQwen3VLTextModel(Qwen3ForCausalLM):
    """Load the Qwen3-VL language-model subset without its vision tower or LM head."""

    supports_hf_from_pretrained = False

    def __init__(self, config) -> None:
        """Construct the exact Qwen3-VL module graph without replacing base layers."""
        TextEncoder.__init__(self, config)
        self._build(config)

    def _make_layer(self, config, prefix: str) -> nn.Module:
        return LingBotVideoQwen3VLDecoderLayer(config, prefix)

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, inputs_embeds=None,
                output_hidden_states=None, **kwargs: Any) -> BaseEncoderOutput:
        """Run explicit Qwen3-VL layers and return the requested hidden-state tuple."""
        del kwargs
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            hidden_states = self.get_input_embeddings(input_ids)
        else:
            hidden_states = inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        if attention_mask is not None and bool(attention_mask.to(torch.bool).all()):
            attention_mask = None

        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if all_hidden_states is not None:
                all_hidden_states += (hidden_states, )
            hidden_states = layer(position_ids, hidden_states, attention_mask)
        hidden_states = self.norm(hidden_states)
        if all_hidden_states is not None:
            all_hidden_states += (hidden_states, )
        return BaseEncoderOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Accept either official compound keys or converted native keys."""
        prefix = "model.language_model."
        return super().load_weights((name.removeprefix(prefix), tensor) for name, tensor in weights
                                    if name.startswith(prefix) or not name.startswith(("model.", "lm_head.")))


EntryClass = LingBotVideoQwen3VLTextModel
