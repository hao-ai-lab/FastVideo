# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastvideo.attention import DistributedAttention
from fastvideo.configs.models.dits.matrixgame3 import MatrixGame3WanVideoConfig
from fastvideo.layers.layernorm import LayerNormScaleShift
from fastvideo.layers.visual_embedding import (
    ModulateProjection,
    PatchEmbed,
    TimestepEmbedder,
    WanCamControlPatchEmbedding,
)
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.matrixgame2.model import (
    init_block_layers,
    project_qkv,
    split_modulation,
    unpatchify_tokens,
)
from fastvideo.models.wan.transformer import WanSelfAttention
from fastvideo.platforms import AttentionBackendEnum

from .action_module import MatrixGame3ActionModule

logger = init_logger(__name__)

FrameIndices = list[int] | tuple[int, ...] | torch.Tensor


def _build_rope_freqs(
    *,
    max_seq_len: int,
    head_dim: int,
    num_heads: int,
    sigma_theta: float = 0.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Complex RoPE table ``[seq, D / 2]``, or ``[heads, seq, D / 2]`` with a theta per head if ``sigma_theta > 0``."""
    kwargs = dict(dtype=torch.float64, device=device)
    theta = torch.tensor([10000.0], **kwargs)
    if sigma_theta > 0:
        theta = 10000.0 * (1 + sigma_theta * torch.linspace(-1, 1, num_heads, **kwargs))

    def build_axis_freqs(c_part: int) -> torch.Tensor:
        omega = 1.0 / torch.pow(theta.unsqueeze(1), (torch.arange(c_part, **kwargs) / c_part).unsqueeze(0))
        angles = torch.arange(max_seq_len, **kwargs).view(1, -1, 1) * omega.unsqueeze(1)
        return torch.polar(torch.ones_like(angles), angles)

    c = head_dim // 2
    freqs = torch.cat([build_axis_freqs(c_part) for c_part in (c - 2 * (c // 3), c // 3, c // 3)], dim=2)
    return freqs if sigma_theta > 0 else freqs.squeeze(0)


def _frame_index_tensor(indices: FrameIndices | None, device: torch.device) -> torch.Tensor | None:
    if torch.is_tensor(indices):
        return indices.to(device=device, dtype=torch.long)
    if indices is None or len(indices) == 0:
        return None
    return torch.tensor(list(indices), device=device, dtype=torch.long)


@torch.amp.autocast("cuda", enabled=False)
def _apply_rope_with_frame_indices(
    x: torch.Tensor,
    freqs: torch.Tensor,
    *,
    height: int,
    width: int,
    frame_indices: FrameIndices,
) -> torch.Tensor:
    num_heads = x.shape[2]
    if not torch.is_tensor(frame_indices):
        frame_indices = torch.tensor(frame_indices, dtype=torch.long)
    frame_indices = frame_indices.to(device=freqs.device, dtype=torch.long).flatten()
    f = int(frame_indices.numel())
    seq_len = f * height * width
    x_complex = torch.view_as_complex(x.to(torch.float32).reshape(x.shape[0], seq_len, num_heads, -1, 2))

    # [seq, heads or 1, D / 2]
    freqs = freqs.permute(1, 0, 2) if freqs.dim() == 3 else freqs.unsqueeze(1)
    c = x.shape[-1] // 2
    freqs_t, freqs_h, freqs_w = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=-1)
    freqs_i = torch.cat(
        [
            freqs_t[frame_indices][:, None, None].expand(-1, height, width, -1, -1),
            freqs_h[:height][None, :, None].expand(f, -1, width, -1, -1),
            freqs_w[:width][None, None, :].expand(f, height, -1, -1, -1),
        ],
        dim=-1,
    ).flatten(0, 2)
    out = torch.view_as_real(x_complex * freqs_i.unsqueeze(0).to(x_complex.dtype)).flatten(3)
    return out.to(dtype=x.dtype)


class MatrixGame3TimeImageEmbedding(nn.Module):

    def __init__(self, dim: int, time_freq_dim: int):
        super().__init__()
        self.time_embedder = TimestepEmbedder(dim, frequency_embedding_size=time_freq_dim, act_layer="silu")
        self.time_modulation = ModulateProjection(dim, factor=6, act_layer="silu")

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        timestep_seq_len: int | None = None,
    ):
        temb = self.time_embedder(timestep, timestep_seq_len)
        timestep_proj = self.time_modulation(temb)
        if encoder_hidden_states is None:
            batch_size = temb.shape[0] if temb.dim() > 1 else timestep.shape[0]
            encoder_hidden_states = torch.zeros((batch_size, 0, temb.shape[-1]), device=temb.device, dtype=temb.dtype)
        return temb, timestep_proj, encoder_hidden_states


class MatrixGame3CrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C] - typically 257 image tokens
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.to_q(x.to(self.to_q.weight.dtype))[0]).view(b, -1, n, d)
        context = context.to(self.to_k.weight.dtype)
        k = self.norm_k(self.to_k(context)[0]).view(b, -1, n, d)
        v = self.to_v(context)[0].view(b, -1, n, d)
        return self.to_out(self.attn(q, k, v).flatten(2))[0]


class MatrixGame3TransformerBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
        prefix: str = "",
        action_config: dict | None = None,
        block_id: int | None = None,
        use_memory: bool = False,
    ):
        super().__init__()
        self.use_memory = use_memory
        action_config = action_config or {}
        self.use_action_module = len(action_config) > 0 and (block_id is None
                                                             or block_id in action_config.get("blocks", []))
        attn1 = DistributedAttention(num_heads=num_heads, head_size=dim // num_heads, causal=False,
                                     supported_attention_backends=supported_attention_backends,
                                     prefix=f"{prefix}.attn1")
        init_block_layers(self, dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, attn1=attn1,
                          attn2_cls=MatrixGame3CrossAttention, action_cls=MatrixGame3ActionModule,
                          action_kwargs=action_config if self.use_action_module else None)
        if self.use_memory:
            self.cam_injector_layer1 = nn.Linear(dim, dim)
            self.cam_injector_layer2 = nn.Linear(dim, dim)
            self.cam_scale_layer = nn.Linear(dim, dim)
            self.cam_shift_layer = nn.Linear(dim, dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs: torch.Tensor,
        # Action Module specific args
        grid_sizes: tuple[int, int, int],
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        mouse_cond_memory: torch.Tensor | None = None,
        keyboard_cond_memory: torch.Tensor | None = None,
        plucker_emb: torch.Tensor | None = None,
        memory_length: int = 0,
        memory_latent_idx: FrameIndices | None = None,
        predict_latent_idx: FrameIndices | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        orig_dtype = hidden_states.dtype
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = split_modulation(
            self.scale_shift_table, temb)

        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states).float() * (1 + scale_msa) + shift_msa).to(orig_dtype)
        query, key, value = project_qkv(self, norm_hidden_states)

        # Indices are pre-built device tensors by MatrixGame3WanModel.forward.
        grid_frames, height, width = grid_sizes
        if predict_latent_idx is None:
            predict_latent_idx = torch.arange(grid_frames - memory_length, device=query.device, dtype=torch.long)
        if memory_length > 0 and memory_latent_idx is None:
            memory_latent_idx = torch.arange(memory_length, device=query.device, dtype=torch.long)

        def apply_rope(x: torch.Tensor) -> torch.Tensor:
            if memory_length == 0:
                return _apply_rope_with_frame_indices(x, freqs, height=height, width=width,
                                                      frame_indices=predict_latent_idx)
            split = memory_length * height * width
            return torch.cat([
                _apply_rope_with_frame_indices(x[:, :split], freqs, height=height, width=width,
                                               frame_indices=memory_latent_idx),
                _apply_rope_with_frame_indices(x[:, split:], freqs, height=height, width=width,
                                               frame_indices=predict_latent_idx),
            ], dim=1)

        attn_output, _ = self.attn1(apply_rope(query), apply_rope(key), value)
        attn_output = self.to_out(attn_output.flatten(2).to(self.to_out.weight.dtype))[0].squeeze(1)
        hidden_states = hidden_states.float() + attn_output.float() * gate_msa.float()
        if self.use_memory and plucker_emb is not None:
            camera = self.cam_injector_layer2(F.silu(self.cam_injector_layer1(plucker_emb))) + plucker_emb
            hidden_states = (1.0 + self.cam_scale_layer(camera)) * hidden_states + self.cam_shift_layer(camera)
        norm_hidden_states = self.self_attn_residual_norm.norm(hidden_states)

        # 2. Cross-attention
        attn_output = self.attn2(norm_hidden_states, context=encoder_hidden_states, context_lens=None)
        # - use_memory / action path: x = norm3(x); x = x + cross_attn(x)
        # - plain path:              x = x + cross_attn(norm3(x))
        if mouse_cond is not None or self.use_memory:
            hidden_states = norm_hidden_states
        hidden_states = hidden_states + attn_output

        ffn_dtype = self.ffn.fc_in.weight.dtype
        if self.action_model is not None and (mouse_cond is not None or keyboard_cond is not None):
            hidden_states = self.action_model(hidden_states.to(ffn_dtype), grid_frames, height, width, mouse_cond,
                                              keyboard_cond, mouse_cond_memory=mouse_cond_memory,
                                              keyboard_cond_memory=keyboard_cond_memory)

        # 3. Feed-forward
        norm_hidden_states = self.cross_attn_residual_norm.norm(hidden_states.float())
        norm_hidden_states = norm_hidden_states * (1 + c_scale_msa) + c_shift_msa
        ff_output = self.ffn(norm_hidden_states.to(ffn_dtype))
        return self.mlp_residual(hidden_states, ff_output, c_gate_msa).to(orig_dtype)


_DEFAULT_MATRIXGAME3_CONFIG = MatrixGame3WanVideoConfig()


class MatrixGame3WanModel(BaseDiT):
    # Marker for action input support (Matrix-Game)
    supports_action_input = True

    _fsdp_shard_conditions = _DEFAULT_MATRIXGAME3_CONFIG._fsdp_shard_conditions
    _compile_conditions = _DEFAULT_MATRIXGAME3_CONFIG._compile_conditions
    _supported_attention_backends = _DEFAULT_MATRIXGAME3_CONFIG._supported_attention_backends
    param_names_mapping = _DEFAULT_MATRIXGAME3_CONFIG.param_names_mapping
    reverse_param_names_mapping = _DEFAULT_MATRIXGAME3_CONFIG.reverse_param_names_mapping
    lora_param_names_mapping = _DEFAULT_MATRIXGAME3_CONFIG.lora_param_names_mapping

    def __init__(self, config: MatrixGame3WanVideoConfig, hf_config: dict[str, Any], **kwargs) -> None:
        super().__init__(config=config, hf_config=hf_config)
        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_channels_latents = config.out_channels
        self.patch_size = config.patch_size
        self.use_memory = getattr(config, "use_memory", False)
        self.sigma_theta = float(getattr(config, "sigma_theta", 0.0))
        self.action_config = getattr(config, "action_config", {})

        self.patch_embedding = PatchEmbed(in_chans=config.in_channels, embed_dim=inner_dim,
                                          patch_size=config.patch_size, flatten=False)
        self.condition_embedder = MatrixGame3TimeImageEmbedding(dim=inner_dim, time_freq_dim=config.freq_dim)
        self.text_embedding = nn.Sequential(nn.Linear(config.text_dim, inner_dim), nn.GELU(approximate="tanh"),
                                            nn.Linear(inner_dim, inner_dim))
        self.camera_patch_embedding = None
        self.c2ws_hidden_states_layer1 = None
        self.c2ws_hidden_states_layer2 = None
        if self.use_memory:
            self.camera_patch_embedding = WanCamControlPatchEmbedding(
                patch_size=config.patch_size, in_chans=getattr(config, "camera_embed_in_channels", 1536),
                embed_dim=inner_dim)
            self.c2ws_hidden_states_layer1 = nn.Linear(inner_dim, inner_dim)
            self.c2ws_hidden_states_layer2 = nn.Linear(inner_dim, inner_dim)

        self.blocks = nn.ModuleList([
            MatrixGame3TransformerBlock(
                inner_dim, config.ffn_dim, config.num_attention_heads, config.qk_norm, config.cross_attn_norm,
                config.eps, self._supported_attention_backends, prefix=f"{getattr(config, 'prefix', 'Wan')}.blocks.{i}",
                action_config=self.action_config, block_id=i, use_memory=self.use_memory)
            for i in range(config.num_layers)
        ])
        self.norm_out = LayerNormScaleShift(inner_dim, norm_type="layer", eps=config.eps, elementwise_affine=False,
                                            dtype=torch.float32, compute_dtype=torch.float32)
        self.proj_out = nn.Linear(inner_dim, config.out_channels * math.prod(config.patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        self.gradient_checkpointing = False

    def _embed_camera(self, c2ws_plucker_emb: torch.Tensor, grid_sizes: tuple[int, int, int], memory_length: int,
                      dtype: torch.dtype) -> torch.Tensor:
        if memory_length > 0 and c2ws_plucker_emb.shape[2] == grid_sizes[0] - memory_length:
            batch, channels, _, height, width = c2ws_plucker_emb.shape
            zeros = c2ws_plucker_emb.new_zeros(batch, channels, memory_length, height, width)
            c2ws_plucker_emb = torch.cat([zeros, c2ws_plucker_emb], dim=2)
        frames, height, width = (size * patch for size, patch in zip(grid_sizes, self.patch_size, strict=True))
        c2ws_plucker_emb = c2ws_plucker_emb[:, :, :frames, :height, :width]
        if c2ws_plucker_emb.shape[2:] != (frames, height, width):
            raise ValueError("Camera conditioning must align with the patchified latent grid, "
                             f"got camera shape {tuple(c2ws_plucker_emb.shape[2:])} vs target "
                             f"{(frames, height, width)}")
        plucker_emb = self.camera_patch_embedding(c2ws_plucker_emb.to(dtype))
        return plucker_emb + self.c2ws_hidden_states_layer2(F.silu(self.c2ws_hidden_states_layer1(plucker_emb)))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        # Action inputs
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        x_memory: torch.Tensor | None = None,
        timestep_memory: torch.Tensor | None = None,
        mouse_cond_memory: torch.Tensor | None = None,
        keyboard_cond_memory: torch.Tensor | None = None,
        c2ws_plucker_emb: torch.Tensor | None = None,
        memory_latent_idx: FrameIndices | None = None,
        predict_latent_idx: FrameIndices | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_hidden_states is not None and not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]

        memory_length = 0
        if x_memory is not None:
            memory_length = x_memory.shape[2]
            hidden_states = torch.cat([x_memory.to(hidden_states.dtype), hidden_states], dim=2)

        device = hidden_states.device
        _, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        grid_sizes = (num_frames // p_t, height // p_h, width // p_w)

        # Pre-build RoPE frame index tensors once per forward so blocks don't
        # do `torch.tensor(list, device=cuda)` per call (host sync).
        max_frame_index = grid_sizes[0]
        if isinstance(predict_latent_idx, tuple) and len(predict_latent_idx) == 2:
            # A pair is a [start, end) range.
            max_frame_index = max(max_frame_index, int(predict_latent_idx[1]))
            predict_latent_idx = torch.arange(*predict_latent_idx, device=device, dtype=torch.long)
        elif predict_latent_idx is not None:
            max_frame_index = max(max_frame_index, int(max(predict_latent_idx)) + 1)
            predict_latent_idx = _frame_index_tensor(predict_latent_idx, device)
        if memory_latent_idx is not None and len(memory_latent_idx) > 0:
            max_frame_index = max(max_frame_index, int(max(memory_latent_idx)) + 1)
        memory_latent_idx = _frame_index_tensor(memory_latent_idx, device)

        freqs = _build_rope_freqs(max_seq_len=2048 if self.use_memory else 1024,
                                  head_dim=self.hidden_size // self.num_attention_heads,
                                  num_heads=self.num_attention_heads,
                                  sigma_theta=self.sigma_theta if self.use_memory else 0.0,
                                  device=device)
        max_seq_len = freqs.shape[-2]
        if max(max_frame_index, *grid_sizes[1:]) > max_seq_len:
            raise ValueError(f"got frames={max_frame_index}, height={grid_sizes[1]}, width={grid_sizes[2]}, "
                             f"max_seq_len={max_seq_len}")

        hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        plucker_emb = None
        if c2ws_plucker_emb is not None and self.camera_patch_embedding is not None:
            plucker_emb = self._embed_camera(c2ws_plucker_emb, grid_sizes, memory_length, hidden_states.dtype)

        # One timestep per token
        if timestep.dim() == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.dim() == 1:
            timestep = timestep.unsqueeze(1).repeat(1, math.prod(grid_sizes))
        elif timestep.dim() == 2 and timestep.shape[1] == num_frames:
            timestep = timestep.repeat_interleave(grid_sizes[1] * grid_sizes[2], dim=1)
        if memory_length > 0:
            if timestep_memory is None:
                raise ValueError("MatrixGame3 requires timestep_memory when x_memory is provided")
            timestep = torch.cat([timestep_memory.to(timestep.dtype), timestep], dim=1)

        temb, timestep_proj, encoder_hidden_states = self.condition_embedder(timestep.flatten(), encoder_hidden_states,
                                                                             timestep_seq_len=timestep.shape[1])
        timestep_proj = timestep_proj.unflatten(2, (6, -1))
        if isinstance(encoder_hidden_states, list):
            encoder_hidden_states = encoder_hidden_states[0]
        elif encoder_hidden_states.ndim == 2:
            encoder_hidden_states = encoder_hidden_states.unsqueeze(0)
        if (encoder_hidden_states.ndim == 3
                and encoder_hidden_states.shape[-1] == self.text_embedding[0].in_features):
            encoder_hidden_states = self.text_embedding(encoder_hidden_states.to(hidden_states.dtype))

        block_kwargs = dict(grid_sizes=grid_sizes, mouse_cond=mouse_cond, keyboard_cond=keyboard_cond,
                            mouse_cond_memory=mouse_cond_memory, keyboard_cond_memory=keyboard_cond_memory,
                            plucker_emb=plucker_emb, memory_length=memory_length, memory_latent_idx=memory_latent_idx,
                            predict_latent_idx=predict_latent_idx)
        for block in self.blocks:
            args = (hidden_states, encoder_hidden_states, timestep_proj, freqs)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, *args, **block_kwargs)
            else:
                hidden_states = block(*args, **block_kwargs)

        shift, scale = (self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).unbind(2)  # [B, tokens, C]
        hidden_states = self.proj_out(self.norm_out(hidden_states, shift, scale))
        return unpatchify_tokens(hidden_states, grid_sizes, self.patch_size)[:, :, memory_length:]
