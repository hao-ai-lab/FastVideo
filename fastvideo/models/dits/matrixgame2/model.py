# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn as nn

from fastvideo.attention import DistributedAttention
from fastvideo.configs.models.dits.matrixgame2 import MatrixGame2WanVideoConfig
from fastvideo.layers.layernorm import (
    FP32LayerNorm,
    LayerNormScaleShift,
    RMSNorm,
    ScaleResidual,
    ScaleResidualLayerNormScaleShift,
)
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.mlp import MLP
from fastvideo.layers.rotary_embedding import _apply_rotary_emb, get_rotary_pos_embed
from fastvideo.layers.visual_embedding import ModulateProjection, PatchEmbed, TimestepEmbedder
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.wan.transformer import (
    WanI2VCrossAttention,
    WanImageEmbedding,
    WanSelfAttention,
    WanT2VCrossAttention,
)
from fastvideo.platforms import AttentionBackendEnum, current_platform

from .action_module import ActionModule

logger = init_logger(__name__)


def init_block_layers(
    block: nn.Module,
    dim: int,
    ffn_dim: int,
    num_heads: int,
    qk_norm: str,
    cross_attn_norm: bool,
    eps: float,
    *,
    attn1: nn.Module,
    attn2_cls: type[nn.Module],
    action_cls: type[nn.Module],
    action_kwargs: dict[str, Any] | None,
    compute_dtype: torch.dtype | None = torch.float32,
) -> None:
    """Build the layers every Matrix-Game block shares.

    The order of the assignments is the order of the block's parameters and of the draws from the init RNG.
    """
    block.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
    block.to_q = ReplicatedLinear(dim, dim, bias=True)
    block.to_k = ReplicatedLinear(dim, dim, bias=True)
    block.to_v = ReplicatedLinear(dim, dim, bias=True)
    block.to_out = ReplicatedLinear(dim, dim, bias=True)
    block.attn1 = attn1
    block.hidden_dim = dim
    block.num_attention_heads = num_heads
    if qk_norm not in ("rms_norm", "rms_norm_across_heads"):
        print("QK Norm type not supported")
        raise Exception
    norm_dim = dim if qk_norm == "rms_norm_across_heads" else dim // num_heads
    block.norm_q = RMSNorm(norm_dim, eps=eps)
    block.norm_k = RMSNorm(norm_dim, eps=eps)
    assert cross_attn_norm is True

    norm_kwargs = dict(norm_type="layer", eps=eps, dtype=torch.float32, compute_dtype=compute_dtype)
    block.self_attn_residual_norm = ScaleResidualLayerNormScaleShift(dim, elementwise_affine=True, **norm_kwargs)
    block.attn2 = attn2_cls(dim, num_heads, qk_norm=qk_norm, eps=eps)
    block.cross_attn_residual_norm = ScaleResidualLayerNormScaleShift(dim, elementwise_affine=False, **norm_kwargs)
    block.action_model = None if action_kwargs is None else action_cls(**action_kwargs)
    block.ffn = MLP(dim, ffn_dim, act_type="gelu_pytorch_tanh")
    block.mlp_residual = ScaleResidual()
    block.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)


def project_qkv(block: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = (block.num_attention_heads, -1)
    query = block.norm_q(block.to_q(hidden_states)[0]).squeeze(1).unflatten(2, heads)
    key = block.norm_k(block.to_k(hidden_states)[0]).squeeze(1).unflatten(2, heads)
    value = block.to_v(hidden_states)[0].squeeze(1).unflatten(2, heads)
    return query, key, value


def split_modulation(scale_shift_table: torch.Tensor, temb: torch.Tensor) -> list[torch.Tensor]:
    """(shift, scale, gate) of the self-attention, then of the feed-forward."""
    if temb.dim() == 4:
        # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
        chunks = [chunk.squeeze(2) for chunk in (scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2)]
    else:
        # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
        chunks = list((scale_shift_table + temb.float()).chunk(6, dim=1))
    assert chunks[0].dtype == torch.float32
    return chunks


def unpatchify_tokens(x: torch.Tensor, grid_sizes: tuple[int, int, int],
                      patch_size: tuple[int, int, int]) -> torch.Tensor:
    x = x.reshape(x.shape[0], *grid_sizes, *patch_size, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.flatten(6, 7).flatten(4, 5).flatten(2, 3)


class MatrixGame2TimeImageEmbedding(nn.Module):

    def __init__(self, dim: int, time_freq_dim: int, image_embed_dim: int | None = None):
        super().__init__()
        self.time_embedder = TimestepEmbedder(dim, frequency_embedding_size=time_freq_dim, act_layer="silu")
        self.time_modulation = ModulateProjection(dim, factor=6, act_layer="silu")
        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,  # Kept for interface compatibility
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ):
        temb = self.time_embedder(timestep, timestep_seq_len)
        timestep_proj = self.time_modulation(temb)
        if encoder_hidden_states_image is not None:
            assert self.image_embedder is not None
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)
        # Matrix-Game 2.0 does not use text embeddings, so encoder_hidden_states is ignored.
        empty_text = torch.zeros((timestep.shape[0], 0, temb.shape[-1]), device=temb.device, dtype=temb.dtype)
        return temb, timestep_proj, empty_text, encoder_hidden_states_image


class MatrixGame2CrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens=None, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C] - typically 257 image tokens
            context_lens(Tensor): Shape [B]
            crossattn_cache(dict): Optional cache for k/v during inference
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.to_q(x)[0]).view(b, -1, n, d)
        if crossattn_cache is not None and crossattn_cache["is_init"]:
            k, v = crossattn_cache["k"], crossattn_cache["v"]
        else:
            if crossattn_cache is not None:
                crossattn_cache["is_init"] = True
            k = self.norm_k(self.to_k(context)[0]).view(b, -1, n, d)
            v = self.to_v(context)[0].view(b, -1, n, d)
            if crossattn_cache is not None:
                crossattn_cache["k"], crossattn_cache["v"] = k, v
        return self.to_out(self.attn(q, k, v).flatten(2))[0]


class MatrixGame2TransformerBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
        prefix: str = "",
        action_config: dict | None = None,
    ):
        super().__init__()
        self.use_action_module = bool(action_config)
        attn1 = DistributedAttention(num_heads=num_heads, head_size=dim // num_heads, causal=False,
                                     supported_attention_backends=supported_attention_backends,
                                     prefix=f"{prefix}.attn1")
        attn2_cls = WanT2VCrossAttention if added_kv_proj_dim is None else WanI2VCrossAttention
        init_block_layers(self, dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, attn1=attn1,
                          attn2_cls=attn2_cls, action_cls=ActionModule, action_kwargs=action_config or None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        # Action Module specific args
        grid_sizes: torch.Tensor,
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        orig_dtype = hidden_states.dtype
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = split_modulation(
            self.scale_shift_table, temb)

        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).to(orig_dtype)
        query, key, value = project_qkv(self, norm_hidden_states)
        cos, sin = freqs_cis
        query = _apply_rotary_emb(query, cos, sin, is_neox_style=False)
        key = _apply_rotary_emb(key, cos, sin, is_neox_style=False)
        attn_output, _ = self.attn1(query, key, value)
        attn_output = self.to_out(attn_output.flatten(2))[0].squeeze(1)
        null = torch.tensor([0], device=hidden_states.device)
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(hidden_states, attn_output, gate_msa, null,
                                                                         null)
        norm_hidden_states, hidden_states = norm_hidden_states.to(orig_dtype), hidden_states.to(orig_dtype)

        # 2. Cross-attention
        attn_output = self.attn2(norm_hidden_states, context=encoder_hidden_states, context_lens=None)
        norm_hidden_states, hidden_states = self.cross_attn_residual_norm(hidden_states, attn_output, 1, c_shift_msa,
                                                                          c_scale_msa)
        norm_hidden_states, hidden_states = norm_hidden_states.to(orig_dtype), hidden_states.to(orig_dtype)

        # The action module changes the residual only: the feed-forward still reads the norm taken before it.
        if self.action_model is not None and (mouse_cond is not None or keyboard_cond is not None):
            frames, height, width = int(grid_sizes[0]), int(grid_sizes[1]), int(grid_sizes[2])
            hidden_states = self.action_model(hidden_states, frames, height, width, mouse_cond, keyboard_cond,
                                              num_frame_per_block=frames)

        # 3. Feed-forward
        return self.mlp_residual(hidden_states, self.ffn(norm_hidden_states), c_gate_msa).to(orig_dtype)


_DEFAULT_MATRIXGAME2_CONFIG = MatrixGame2WanVideoConfig()


class MatrixGame2WanModel(BaseDiT):
    # Marker for action input support (Matrix-Game)
    supports_action_input = True

    _fsdp_shard_conditions = _DEFAULT_MATRIXGAME2_CONFIG._fsdp_shard_conditions
    _compile_conditions = _DEFAULT_MATRIXGAME2_CONFIG._compile_conditions
    _supported_attention_backends = _DEFAULT_MATRIXGAME2_CONFIG._supported_attention_backends
    param_names_mapping = _DEFAULT_MATRIXGAME2_CONFIG.param_names_mapping
    reverse_param_names_mapping = _DEFAULT_MATRIXGAME2_CONFIG.reverse_param_names_mapping
    lora_param_names_mapping = _DEFAULT_MATRIXGAME2_CONFIG.lora_param_names_mapping

    def __init__(self, config: MatrixGame2WanVideoConfig, hf_config: dict[str, Any], **kwargs) -> None:
        super().__init__(config=config, hf_config=hf_config)
        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_channels_latents = config.out_channels
        self.patch_size = config.patch_size
        self.action_config = getattr(config, "action_config", {})

        self.patch_embedding = PatchEmbed(in_chans=config.in_channels, embed_dim=inner_dim,
                                          patch_size=config.patch_size, flatten=False)
        self.condition_embedder = MatrixGame2TimeImageEmbedding(inner_dim, config.freq_dim, config.image_dim)
        self.blocks = nn.ModuleList([
            MatrixGame2TransformerBlock(
                inner_dim, config.ffn_dim, config.num_attention_heads, config.qk_norm, config.cross_attn_norm,
                config.eps, config.added_kv_proj_dim, self._supported_attention_backends,
                prefix=f"{getattr(config, 'prefix', 'Wan')}.blocks.{i}", action_config=self.action_config)
            for i in range(config.num_layers)
        ])
        self.norm_out = LayerNormScaleShift(inner_dim, norm_type="layer", eps=config.eps, elementwise_affine=False,
                                            dtype=torch.float32, compute_dtype=torch.float32)
        self.proj_out = nn.Linear(inner_dim, config.out_channels * math.prod(config.patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        # Action inputs
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_hidden_states is not None and not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if isinstance(encoder_hidden_states_image, list) and len(encoder_hidden_states_image) > 0:
            encoder_hidden_states_image = encoder_hidden_states_image[0]
        elif not isinstance(encoder_hidden_states_image, torch.Tensor):
            encoder_hidden_states_image = None

        _, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        grid = (num_frames // p_t, height // p_h, width // p_w)

        # Get rotary embeddings. forward never shards the token sequence, so
        # every SP rank holds all of it and needs the full, unsharded RoPE
        # table. DistributedAttention's all-to-all then gathers sp_size copies
        # of the sequence; attending over identical copies gives the SP=1
        # result at sp_size times the attention cost. Sharding the sequence
        # like Wan would remove that, but ActionModule attends over all
        # frames per spatial position and would need a gather (see #2136).
        d = self.hidden_size // self.num_attention_heads
        freqs_cis = tuple(
            freqs.to(hidden_states.device).float() for freqs in get_rotary_pos_embed(
                grid,
                self.hidden_size,
                self.num_attention_heads,
                [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)],
                dtype=torch.float32 if current_platform.is_mps() else torch.float64,
                rope_theta=10000,
            ))

        hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        if timestep.dim() == 2:
            timestep = timestep.flatten()
        temb, timestep_proj, context, image_context = self.condition_embedder(timestep, encoder_hidden_states,
                                                                              encoder_hidden_states_image)
        timestep_proj = timestep_proj.unflatten(1, (6, -1))
        if image_context is not None:
            context = torch.concat([image_context, context], dim=1)

        action_kwargs = dict(grid_sizes=torch.tensor(grid, device=hidden_states.device),
                             mouse_cond=mouse_cond,
                             keyboard_cond=keyboard_cond)
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, context, timestep_proj,
                                                                  freqs_cis, **action_kwargs)
            else:
                hidden_states = block(hidden_states, context, timestep_proj, freqs_cis, **action_kwargs)

        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hidden_states = self.proj_out(self.norm_out(hidden_states, shift, scale))
        return unpatchify_tokens(hidden_states, grid, self.patch_size)
