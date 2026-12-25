# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/models/clip.py
# Adapted from transformers: https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/clip/modeling_clip.py
"""Minimal implementation of CLIPVisionModel intended to be only used
within a vision language model."""
from collections.abc import Iterable
from dataclasses import replace

import torch
import torch.nn as nn

from fastvideo.attention import LocalAttention
from fastvideo.configs.models.encoders import BaseEncoderOutput, CLIPTextConfig, CLIPVisionConfig
from fastvideo.distributed import divide, get_tp_world_size
from fastvideo.layers.activation import get_act_fn
from fastvideo.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from fastvideo.logger import init_logger
from fastvideo.models.encoders.base import ImageEncoder, TextEncoder
from fastvideo.models.encoders.vision import resolve_visual_encoder_outputs
from fastvideo.models.loader.weight_utils import default_weight_loader

logger = init_logger(__name__)


# Adapted from https://github.com/huggingface/transformers/blob/v4.39.0/src/transformers/models/clip/modeling_clip.py#L164 # noqa
class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, config: CLIPVisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        assert self.image_size % self.patch_size == 0
        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(config.num_channels, self.embed_dim, kernel_size=self.patch_size,
                                         stride=self.patch_size, bias=False)
        self.num_patches = (self.image_size // self.patch_size)**2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        class_embeds = self.class_embedding.expand(pixel_values.shape[0], 1, -1)
        return torch.cat([class_embeds, patch_embeds], dim=1) + self.position_embedding(self.position_ids)


class CLIPTextEmbeddings(nn.Module):
    def __init__(self, config: CLIPTextConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.register_buffer("position_ids",
                             torch.arange(config.max_position_embeddings).expand((1, -1)),
                             persistent=False)

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None) -> torch.Tensor:
        if input_ids is not None:
            seq_length = input_ids.shape[-1]
        elif inputs_embeds is not None:
            seq_length = inputs_embeds.shape[-2]
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")
        max_position_embedding = self.position_embedding.weight.shape[0]
        if seq_length > max_position_embedding:
            raise ValueError(f"Sequence length must be less than max_position_embeddings (got `sequence length`: "
                             f"{seq_length} and max_position_embeddings: {max_position_embedding}")
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        return inputs_embeds + self.position_embedding(position_ids)


class CLIPAttention(nn.Module):
    def __init__(self, config: CLIPVisionConfig | CLIPTextConfig, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads "
                             f"(got `embed_dim`: {self.embed_dim} and `num_heads`:"
                             f" {self.num_heads}).")
        self.scale = self.head_dim**-0.5 if config.enable_scale else None
        self.dropout = config.attention_dropout
        self.qkv_proj = QKVParallelLinear(self.embed_dim, self.head_dim, self.num_heads, quant_config=quant_config,
                                          prefix=f"{prefix}.qkv_proj")
        self.out_proj = RowParallelLinear(self.embed_dim, self.embed_dim, quant_config=quant_config,
                                          prefix=f"{prefix}.out_proj")
        self.tp_size = get_tp_world_size()
        self.num_heads_per_partition = divide(self.num_heads, self.tp_size)
        self.attn = LocalAttention(self.num_heads_per_partition, self.head_dim, self.num_heads_per_partition,
                                   softmax_scale=self.scale, causal=config.is_causal,
                                   supported_attention_backends=config._supported_attention_backends)

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, hidden_states: torch.Tensor):
        """Input shape: Batch x Time x Channel"""
        qkv_states, _ = self.qkv_proj(hidden_states)
        q, k, v = [
            states.reshape(*states.shape[:2], self.num_heads_per_partition, self.head_dim)
            for states in qkv_states.chunk(3, dim=-1)
        ]
        attn_output = self.attn(q, k, v)
        attn_output = attn_output.reshape(*attn_output.shape[:2], self.num_heads_per_partition * self.head_dim)
        return self.out_proj(attn_output)[0], None


class CLIPMLP(nn.Module):
    def __init__(self, config: CLIPVisionConfig | CLIPTextConfig, quant_config=None, prefix="") -> None:
        super().__init__()
        self.config = config
        self.activation_fn = get_act_fn(config.hidden_act)
        self.fc1 = ColumnParallelLinear(config.hidden_size, config.intermediate_size, bias=True,
                                        quant_config=quant_config, prefix=f"{prefix}.fc1")
        self.fc2 = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=True,
                                     quant_config=quant_config, prefix=f"{prefix}.fc2")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(hidden_states)[0]))[0]


class CLIPEncoderLayer(nn.Module):
    def __init__(self, config: CLIPTextConfig | CLIPVisionConfig, quant_config=None, prefix="") -> None:
        super().__init__()
        self.self_attn = CLIPAttention(config, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(hidden_states=self.layer_norm1(hidden_states))[0]
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class CLIPEncoder(nn.Module):
    def __init__(self, config: CLIPVisionConfig | CLIPTextConfig, quant_config=None, num_hidden_layers_override=None,
                 prefix="") -> None:
        super().__init__()
        self.config = config
        num_hidden_layers = (config.num_hidden_layers
                             if num_hidden_layers_override is None else num_hidden_layers_override)
        self.layers = nn.ModuleList(
            CLIPEncoderLayer(config, quant_config=quant_config, prefix=f"{prefix}.layers.{i}")
            for i in range(num_hidden_layers))

    def forward(self, inputs_embeds: torch.Tensor, return_all_hidden_states: bool) -> list[torch.Tensor]:
        """Return the embeddings and every layer output, or only the last layer output, as a list."""
        hidden_states = inputs_embeds
        hidden_states_pool = [hidden_states]
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states)
            if return_all_hidden_states:
                hidden_states_pool.append(hidden_states)
        return hidden_states_pool if return_all_hidden_states else [hidden_states]


class CLIPTextTransformer(nn.Module):
    def __init__(self, config: CLIPTextConfig, quant_config=None, num_hidden_layers_override=None, prefix=""):
        super().__init__()
        self.config = config
        self.embeddings = CLIPTextEmbeddings(config)
        self.encoder = CLIPEncoder(config, quant_config, num_hidden_layers_override, prefix)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        # For `pooled_output` computation
        self.eos_token_id = config.eos_token_id

    def forward(self, input_ids, position_ids=None, attention_mask=None, inputs_embeds=None,
                output_hidden_states=None) -> BaseEncoderOutput:
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states
        if input_ids is None:
            raise ValueError("You have to specify input_ids")
        input_ids = input_ids.view(-1, input_ids.shape[-1])

        # CLIP's text model uses a causal mask; CLIPAttention gets it from `config.is_causal`.
        # https://github.com/openai/CLIP/blob/cfcffb90e69f37bf2ff1e988237a0fbe41f33c04/clip/model.py#L324
        encoder_outputs = self.encoder(inputs_embeds=self.embeddings(input_ids=input_ids, position_ids=position_ids),
                                       return_all_hidden_states=output_hidden_states)
        last_hidden_state = self.final_layer_norm(encoder_outputs[-1])

        # casting to torch.int for onnx compatibility: argmax doesn't support int64 inputs with opset 14
        int_ids = input_ids.to(dtype=torch.int, device=last_hidden_state.device)
        if self.eos_token_id == 2:
            # The `eos_token_id` was incorrect before PR #24773: Let's keep what have been done here.
            # A CLIP model with such `eos_token_id` in the config can't work correctly with extra new tokens added
            # take features from the eot embedding (eot_token is the highest number in each sequence)
            eos_positions = int_ids.argmax(dim=-1)
        else:
            # The config gets updated `eos_token_id` from PR #24773 (so the use of exta new tokens is possible)
            # We need to get the first position of `eos_token_id` value (`pad_token_ids` might equal to `eos_token_id`)
            # Note: we assume each sequence (along batch dim.) contains an `eos_token_id` (e.g. prepared by the tokenizer)
            eos_positions = (int_ids == self.eos_token_id).int().argmax(dim=-1)
        batch_indices = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        return BaseEncoderOutput(
            last_hidden_state=last_hidden_state,
            pooler_output=last_hidden_state[batch_indices, eos_positions],
            hidden_states=encoder_outputs,
        )


class CLIPTextModel(TextEncoder):
    def __init__(self, config: CLIPTextConfig) -> None:
        super().__init__(config)
        self.text_model = CLIPTextTransformer(config=config, quant_config=config.quant_config, prefix=config.prefix)

    def forward(self, input_ids, position_ids=None, attention_mask=None, inputs_embeds=None, output_hidden_states=None,
                **kwargs) -> BaseEncoderOutput:
        return self.text_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               output_hidden_states=output_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        weights = list(weights)
        # Some checkpoints (Kandinsky6's, for one) save CLIP's
        # inner CLIPTextTransformer's own state_dict() directly, without the
        # `text_model.` prefix this class's `self.text_model` wrapper puts on
        # every parameter -- unlike other checkpoints already loaded through
        # this class (e.g. Kandinsky5's), whose keys already include it.
        # Detect and normalize once, up front, rather than guessing per key.
        needs_text_model_prefix = bool(weights) and not any(name.startswith("text_model.") for name, _ in weights)

        for name, loaded_weight in weights:
            if needs_text_model_prefix:
                name = f"text_model.{name}"
            # Handle q_proj, k_proj, v_proj -> qkv_proj mapping
            shard_id = next((shard for shard in "qkv" if f"{shard}_proj" in name), None)
            if shard_id is not None:
                name = name.replace(f"{shard_id}_proj", "qkv_proj")
            if name not in params_dict:
                continue
            param = params_dict[name]
            if shard_id is not None:
                param.weight_loader(param, loaded_weight, shard_id)
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class CLIPTextModelWithProjection(CLIPTextModel):
    def __init__(self, config: CLIPTextConfig) -> None:
        super().__init__(config)
        self.text_projection = nn.Linear(config.hidden_size, config.projection_dim, bias=False)

    def forward(self, input_ids, position_ids=None, attention_mask=None, inputs_embeds=None, output_hidden_states=None,
                **kwargs) -> BaseEncoderOutput:
        outputs = super().forward(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
                                  inputs_embeds=inputs_embeds, output_hidden_states=output_hidden_states, **kwargs)
        pooled = outputs.pooler_output
        return replace(outputs, pooler_output=self.text_projection(pooled) if pooled is not None else None)


class CLIPVisionTransformer(nn.Module):
    def __init__(self, config: CLIPVisionConfig, quant_config=None, num_hidden_layers_override=None,
                 require_post_norm=None, prefix="") -> None:
        super().__init__()
        self.config = config
        self.embeddings = CLIPVisionEmbeddings(config)
        # NOTE: This typo of "layrnorm" is not fixed on purpose to match
        # the original transformers code and name of the model weights.
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.encoder = CLIPEncoder(config, quant_config, num_hidden_layers_override, f"{prefix}.encoder")

        num_layers = len(self.encoder.layers)
        if num_layers > config.num_hidden_layers:
            raise ValueError(f"The original encoder only has {config.num_hidden_layers} "
                             f"layers, but you requested {num_layers} layers.")
        # If possible, skip post_layernorm to conserve memory
        if require_post_norm is None:
            require_post_norm = num_layers == config.num_hidden_layers
        self.post_layernorm = (nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
                               if require_post_norm else None)

    def forward(self, pixel_values: torch.Tensor, feature_sample_layers: list[int] | None = None) -> torch.Tensor:
        return_all_hidden_states = feature_sample_layers is not None
        encoder_outputs = self.encoder(inputs_embeds=self.pre_layrnorm(self.embeddings(pixel_values)),
                                       return_all_hidden_states=return_all_hidden_states)
        # Handle post-norm (if applicable) and stacks feature layers if needed
        return resolve_visual_encoder_outputs(encoder_outputs if return_all_hidden_states else encoder_outputs[0],
                                              feature_sample_layers, self.post_layernorm, self.config.num_hidden_layers)


class CLIPVisionModel(ImageEncoder):
    config_class = CLIPVisionConfig
    main_input_name = "pixel_values"
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(self, config: CLIPVisionConfig) -> None:
        super().__init__(config)
        self.vision_model = CLIPVisionTransformer(config=config,
                                                  quant_config=config.quant_config,
                                                  num_hidden_layers_override=config.num_hidden_layers_override,
                                                  require_post_norm=config.require_post_norm,
                                                  prefix=f"{config.prefix}.vision_model")

    def forward(self, pixel_values: torch.Tensor, feature_sample_layers: list[int] | None = None,
                **kwargs) -> BaseEncoderOutput:
        return BaseEncoderOutput(last_hidden_state=self.vision_model(pixel_values, feature_sample_layers))

    @property
    def device(self):
        return next(self.parameters()).device

    # (TODO) Add prefix argument for filtering out weights to be loaded
    #        ref: https://github.com/vllm-project/vllm/pull/7186#discussion_r1734163986
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        layer_count = len(self.vision_model.encoder.layers)
        for name, loaded_weight in weights:
            if name.startswith("visual_projection"):
                continue
            # post_layernorm is not needed in CLIPVisionModel
            if name.startswith("vision_model.post_layernorm") and self.vision_model.post_layernorm is None:
                continue
            # omit layers when num_hidden_layers_override is set
            if name.startswith("vision_model.encoder.layers") and int(name.split(".")[3]) >= layer_count:
                continue

            for param_name, weight_name, shard_id in self.config.arch_config.stacked_params_mapping:
                if weight_name in name:
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    break
            else:
                param = params_dict[name]
                getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


# Entry point for model registry
EntryClass = [CLIPTextModel, CLIPVisionModel]
