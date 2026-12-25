# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

PYTEST_DONT_REWRITE = True

import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.nn.attention.flex_attention import BlockMask
from fastvideo.forward_context import get_forward_context

flex_attention = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")

from fastvideo.attention import LocalAttention
from fastvideo.configs.models.dits.matrixgame2 import MatrixGame2WanVideoConfig
from fastvideo.distributed.parallel_state import get_sp_world_size
from fastvideo.layers.layernorm import LayerNormScaleShift
from fastvideo.layers.rotary_embedding import get_rotary_pos_embed
from fastvideo.layers.visual_embedding import PatchEmbed
from fastvideo.logger import init_logger
from fastvideo.models.dits._relative_rope import relativistic_window_offsets
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.wan.transformer import WanT2VCrossAttention
from fastvideo.platforms import AttentionBackendEnum, current_platform

from .action_module import ActionModule
from .model import (
    MatrixGame2CrossAttention,
    MatrixGame2TimeImageEmbedding,
    init_block_layers,
    project_qkv,
    unpatchify_tokens,
)
from .utils import retain_kv_with_sink

logger = init_logger(__name__)


def causal_rope_apply(x: torch.Tensor, grid_sizes: tuple[int, int, int], freqs: torch.Tensor, start_frame: int = 0):
    n, c = x.size(2), x.size(3) // 2
    f, h, w = grid_sizes
    seq_len = f * h * w
    freqs_t, freqs_h, freqs_w = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_i = torch.cat(
        [
            freqs_t[start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(seq_len, 1, -1)

    output = []
    for x_i in x:
        rotated = torch.view_as_complex(x_i[:seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)) * freqs_i
        output.append(torch.cat([torch.view_as_real(rotated).flatten(2), x_i[seq_len:]]))
    return torch.stack(output).type_as(x)


def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    inv_freq = 1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
    freqs = torch.outer(torch.arange(max_seq_len), inv_freq)
    return torch.polar(torch.ones_like(freqs), freqs)


class CausalMatrixGame2TimeImageEmbedding(MatrixGame2TimeImageEmbedding):

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ):
        temb, timestep_proj, _, encoder_hidden_states_image = super().forward(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len)
        return temb, timestep_proj, None, encoder_hidden_states_image


class CausalMatrixGame2SelfAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        local_attn_size: int = -1,
        sink_size: int = 0,
        qk_norm: bool = True,
        eps: float = 1e-6,
        rope_cache_policy: str = "absolute",
    ) -> None:
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.rope_cache_policy = rope_cache_policy
        self._freqs_cache = None
        self.attn = LocalAttention(
            num_heads=num_heads, head_size=self.head_dim, dropout_rate=0, softmax_scale=None, causal=False,
            supported_attention_backends=(AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        block_mask: BlockMask,
        grid_sizes: tuple[int, int, int],
        kv_cache: dict | None = None,
        current_start: int = 0,
        cache_start: int | None = None,
    ):
        if self._freqs_cache is None or self._freqs_cache.device != q.device:
            axis_dim = 2 * (self.head_dim // 6)
            self._freqs_cache = torch.cat(
                [rope_params(1024, dim) for dim in (self.head_dim - 2 * axis_dim, axis_dim, axis_dim)],
                dim=1).to(q.device)
        freqs = self._freqs_cache

        frame_seqlen = int(grid_sizes[1] * grid_sizes[2])
        # relativistic defers roping until the cache window is known (and caches raw k)
        relativistic = self.rope_cache_policy == "relativistic" and kv_cache is not None
        if not relativistic:
            start_frame = 0 if kv_cache is None else current_start // frame_seqlen
            roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
            roped_key = causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)

        if kv_cache is None:
            padded_length = math.ceil(q.shape[1] / 128) * 128 - q.shape[1]
            query, key, value = [
                torch.cat([x, x.new_zeros(x.shape[0], padded_length, x.shape[2], x.shape[3])], dim=1).transpose(2, 1)
                for x in (roped_query, roped_key, v)
            ]
            return flex_attention(query=query, key=key, value=value,
                                  block_mask=block_mask)[:, :, :-padded_length].transpose(2, 1)

        for name in ("k", "v"):
            cached = kv_cache[name].detach()
            kv_cache[name] = cached.clone() if torch.is_grad_enabled() else cached

        num_new_tokens = q.shape[1]
        current_end = current_start + num_new_tokens
        sink_tokens = self.sink_size * frame_seqlen
        max_attention_size = (15 if self.local_attn_size == -1 else self.local_attn_size) * frame_seqlen
        global_end_index = int(kv_cache["global_end_index"])
        local_end_index_prev = int(kv_cache["local_end_index"])

        local_end_index = local_end_index_prev + current_end - global_end_index
        num_evicted_tokens = num_new_tokens + local_end_index_prev - kv_cache["k"].shape[1]
        if current_end > global_end_index and num_evicted_tokens > 0:
            # Shift the tokens after the sink left by the overflow.
            num_rolled_tokens = local_end_index_prev - num_evicted_tokens - sink_tokens
            src = sink_tokens + num_evicted_tokens
            for name in ("k", "v"):
                kv_cache[name][:, sink_tokens:sink_tokens +
                               num_rolled_tokens] = kv_cache[name][:, src:src + num_rolled_tokens].clone()
            local_end_index -= num_evicted_tokens
        local_start_index = local_end_index - num_new_tokens
        kv_cache["k"][:, local_start_index:local_end_index] = k if relativistic else roped_key
        kv_cache["v"][:, local_start_index:local_end_index] = v

        k_for_attn, v_for_attn = retain_kv_with_sink(kv_cache["k"][:, :local_end_index],
                                                     kv_cache["v"][:, :local_end_index],
                                                     min(local_end_index, max_attention_size), sink_tokens)
        if relativistic:
            window_len, query_lo, _ = relativistic_window_offsets(local_end_index, num_new_tokens, max_attention_size)
            window_grid = (window_len // frame_seqlen, int(grid_sizes[1]), int(grid_sizes[2]))
            roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=query_lo // frame_seqlen).type_as(v)
            k_for_attn = causal_rope_apply(k_for_attn, window_grid, freqs, start_frame=0).type_as(v)

        x = torch.nn.functional.scaled_dot_product_attention(roped_query.transpose(1, 2), k_for_attn.transpose(1, 2),
                                                             v_for_attn.transpose(1, 2)).transpose(1, 2)
        for name, index in (("global_end_index", current_end), ("local_end_index", local_end_index)):
            if isinstance(kv_cache[name], torch.Tensor):
                kv_cache[name].fill_(index)
            else:
                kv_cache[name] = index
        return x


class CausalMatrixGame2TransformerBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        local_attn_size: int = -1,
        sink_size: int = 0,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: int | None = None,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
        prefix: str = "",
        action_config: dict | None = None,
        block_idx: int = 0,
        rope_cache_policy: str = "absolute",
    ):
        super().__init__()
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        action_kwargs = None
        if action_config and block_idx in action_config.get("blocks", []):
            required = ("heads_num", "hidden_size", "img_hidden_size", "keyboard_hidden_dim", "keyboard_dim_in",
                        "enable_mouse", "enable_keyboard", "windows_size", "rope_theta", "rope_dim_list", "patch_size",
                        "qk_norm", "qkv_bias", "vae_time_compression_ratio")
            action_kwargs = dict({name: action_config[name] for name in required},
                                 mouse_hidden_dim=action_config.get("mouse_hidden_dim", 0),
                                 mouse_dim_in=action_config.get("mouse_dim_in", 0),
                                 mouse_qk_dim_list=action_config.get("mouse_qk_dim_list", [8, 28, 28]),
                                 local_attn_size=local_attn_size,
                                 sink_size=sink_size)
        attn1 = CausalMatrixGame2SelfAttention(dim, num_heads, local_attn_size=local_attn_size, sink_size=sink_size,
                                               qk_norm=qk_norm, eps=eps, rope_cache_policy=rope_cache_policy)
        attn2_cls = WanT2VCrossAttention if added_kv_proj_dim is None else MatrixGame2CrossAttention
        init_block_layers(self, dim, ffn_dim, num_heads, qk_norm, cross_attn_norm, eps, attn1=attn1,
                          attn2_cls=attn2_cls, action_cls=ActionModule, action_kwargs=action_kwargs, compute_dtype=None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        block_mask: BlockMask,
        grid_sizes: tuple[int, int, int],
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        block_mask_mouse: BlockMask | None = None,
        block_mask_keyboard: BlockMask | None = None,
        num_frame_per_block: int = 1,
        use_rope_keyboard: bool = True,
        kv_cache: dict | None = None,
        kv_cache_mouse: dict | None = None,
        kv_cache_keyboard: dict | None = None,
        crossattn_cache: dict | None = None,
        current_start: int = 0,
        cache_start: int | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        assert temb.ndim == 4
        bs, seq_length, _ = hidden_states.shape
        num_frames = temb.shape[1]
        frame_seqlen = seq_length // num_frames
        orig_dtype = hidden_states.dtype

        e = self.scale_shift_table + temb
        assert e.shape == (bs, num_frames, 6, self.hidden_dim)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = e.chunk(6, dim=2)

        def modulated_norm(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            x = self.norm1(x).unflatten(dim=1, sizes=(num_frames, frame_seqlen))
            return (x * (1 + scale) + shift).flatten(1, 2)

        query, key, value = project_qkv(self, modulated_norm(hidden_states, shift_msa, scale_msa))
        attn_output = self.attn1(query, key, value, freqs_cis, block_mask, grid_sizes, kv_cache, current_start,
                                 cache_start)
        attn_output = self.to_out(attn_output.flatten(2))[0].squeeze(1)
        null = torch.tensor([0], device=hidden_states.device)
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(hidden_states, attn_output, gate_msa, null,
                                                                         null)

        # norm3 weights are loaded into self_attn_residual_norm.norm
        hidden_states = hidden_states + self.attn2(norm_hidden_states, context=encoder_hidden_states, context_lens=None,
                                                   crossattn_cache=crossattn_cache)

        if self.action_model is not None and (mouse_cond is not None or keyboard_cond is not None):
            hidden_states = self.action_model(
                hidden_states, grid_sizes[0], grid_sizes[1], grid_sizes[2], mouse_cond, keyboard_cond, block_mask_mouse,
                block_mask_keyboard, is_causal=True, kv_cache_mouse=kv_cache_mouse, kv_cache_keyboard=kv_cache_keyboard,
                start_frame=current_start // frame_seqlen, use_rope_keyboard=use_rope_keyboard,
                num_frame_per_block=num_frame_per_block)

        ff_output = self.ffn(modulated_norm(hidden_states, c_shift_msa, c_scale_msa))
        return self.mlp_residual(hidden_states, ff_output, c_gate_msa).to(orig_dtype)


def _check_causal_window(local_attn_size: int, sink_size: int) -> None:
    if sink_size < 0:
        raise ValueError("sink_size must be non-negative")
    if local_attn_size != -1 and sink_size >= local_attn_size:
        raise ValueError("sink_size must be smaller than local_attn_size for MatrixGame2 causal attention")


def _blockwise_causal_mask(label: str, device: torch.device | str, num_frames: int, frame_seqlen: int,
                           num_frame_per_block: int, local_attn_size: int, sink_size: int, *, pad_to: int,
                           kv_per_frame: int) -> BlockMask:
    """Causal mask over blocks of frames: ``frame_seqlen`` query and ``kv_per_frame`` key/value tokens per frame."""
    query_length = num_frames * frame_seqlen
    kv_length = num_frames * kv_per_frame
    query_padded = math.ceil(query_length / pad_to) * pad_to
    kv_padded = math.ceil(kv_length / pad_to) * pad_to

    # Each query token sees the key/value tokens before the end of its block.
    ends = torch.zeros(query_padded, device=device, dtype=torch.long)
    block_length = frame_seqlen * num_frame_per_block
    for block, start in enumerate(range(0, query_length, block_length), start=1):
        ends[start:start + block_length] = block * num_frame_per_block * kv_per_frame
    sink_end = sink_size * kv_per_frame
    window = local_attn_size * kv_per_frame

    def attention_mask(b, h, q_idx, kv_idx):
        visible = kv_idx < ends[q_idx]
        if local_attn_size != -1:
            visible = visible & ((kv_idx < sink_end) | (kv_idx >= (ends[q_idx] - window)))
        return visible | (q_idx == kv_idx)

    block_mask = create_block_mask(attention_mask, B=None, H=None, Q_LEN=query_padded, KV_LEN=kv_padded, _compile=False,
                                   device=device)
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("cache a block wise causal mask%s with block size of %s frames", label, num_frame_per_block)
    return block_mask


_DEFAULT_MATRIXGAME2_CONFIG = MatrixGame2WanVideoConfig()


class CausalMatrixGame2WanModel(BaseDiT):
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
        self.attention_head_dim = config.attention_head_dim
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.patch_size = config.patch_size

        # Long tuning controls the causal window from YAML; consume it here
        # like Wan so train wrappers do not need runtime patching.
        arch_cfg = getattr(config, "arch_config", None)
        self.local_attn_size = getattr(arch_cfg, "local_attn_size", getattr(config, "local_attn_size", -1))
        self.sink_size = getattr(arch_cfg, "sink_size", getattr(config, "sink_size", 0))
        _check_causal_window(self.local_attn_size, self.sink_size)
        self.rope_cache_policy = getattr(arch_cfg, "rope_cache_policy",
                                         getattr(config, "rope_cache_policy", "absolute"))
        self.action_config = getattr(arch_cfg, "action_config", {})

        self.patch_embedding = PatchEmbed(in_chans=config.in_channels, embed_dim=inner_dim,
                                          patch_size=config.patch_size, flatten=False)
        self.condition_embedder = CausalMatrixGame2TimeImageEmbedding(inner_dim, config.freq_dim, config.image_dim)
        self.blocks = nn.ModuleList([
            CausalMatrixGame2TransformerBlock(
                inner_dim, config.ffn_dim, config.num_attention_heads, self.local_attn_size, self.sink_size,
                config.qk_norm, config.cross_attn_norm, config.eps, config.added_kv_proj_dim,
                self._supported_attention_backends, prefix=f"{getattr(config, 'prefix', 'Wan')}.blocks.{i}",
                action_config=self.action_config, block_idx=i, rope_cache_policy=self.rope_cache_policy)
            for i in range(config.num_layers)
        ])
        self.norm_out = LayerNormScaleShift(inner_dim, norm_type="layer", eps=config.eps, elementwise_affine=False,
                                            dtype=torch.float32)
        self.proj_out = nn.Linear(inner_dim, config.out_channels * math.prod(config.patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        self.gradient_checkpointing = False
        self.block_mask = self.block_mask_keyboard = self.block_mask_mouse = None
        self.use_rope_keyboard = True
        self.num_frame_per_block = getattr(arch_cfg, "num_frames_per_block", getattr(config, "num_frame_per_block", 1))
        self.__post_init__()

    def set_causal_attention_window(self, *, local_attn_size: int | None = None, sink_size: int | None = None) -> None:
        local_attn_size = self.local_attn_size if local_attn_size is None else int(local_attn_size)
        sink_size = self.sink_size if sink_size is None else int(sink_size)
        _check_causal_window(local_attn_size, sink_size)
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.block_mask = self.block_mask_keyboard = self.block_mask_mouse = None
        for block in self.blocks:
            for module in (block, getattr(block, "attn1", None), getattr(block, "action_model", None)):
                if hasattr(module, "local_attn_size"):
                    module.local_attn_size = local_attn_size
                if hasattr(module, "sink_size"):
                    module.sink_size = sink_size

    def set_sink_size(self, sink_size: int) -> None:
        self.set_causal_attention_window(sink_size=sink_size)

    @staticmethod
    def _prepare_blockwise_causal_attn_mask(
        device: torch.device | str,
        num_frames: int = 9,
        frame_seqlen: int = 880,
        num_frame_per_block: int = 1,
        local_attn_size: int = -1,
        sink_size: int = 0,
    ) -> BlockMask:
        return _blockwise_causal_mask("", device, num_frames, frame_seqlen, num_frame_per_block, local_attn_size,
                                      sink_size, pad_to=128, kv_per_frame=frame_seqlen)

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_keyboard(
        device: torch.device | str,
        num_frames: int = 9,
        frame_seqlen: int = 880,
        num_frame_per_block: int = 1,
        local_attn_size: int = -1,
        sink_size: int = 0,
    ) -> BlockMask:
        return _blockwise_causal_mask(" for keyboard", device, num_frames, frame_seqlen, num_frame_per_block,
                                      local_attn_size, sink_size, pad_to=32, kv_per_frame=1)

    @staticmethod
    def _prepare_blockwise_causal_attn_mask_action(
        device: torch.device | str,
        num_frames: int = 9,
        frame_seqlen: int = 1,
        num_frame_per_block: int = 1,
        local_attn_size: int = -1,
        sink_size: int = 0,
    ) -> BlockMask:
        return _blockwise_causal_mask(" for action", device, num_frames, frame_seqlen, num_frame_per_block,
                                      local_attn_size, sink_size, pad_to=32, kv_per_frame=1)

    def _build_block_mask(self, name: str, device: torch.device, num_frames: int,
                          grid_sizes: tuple[int, int, int]) -> BlockMask:
        """The mask kept in the attribute ``name``."""
        frame_seqlen = grid_sizes[1] * grid_sizes[2]
        if name == "block_mask":
            prepare = self._prepare_blockwise_causal_attn_mask
        elif name == "block_mask_keyboard" and not self.use_rope_keyboard:
            prepare = self._prepare_blockwise_causal_attn_mask_keyboard
        else:
            prepare, frame_seqlen = self._prepare_blockwise_causal_attn_mask_action, 1
        return prepare(device=device, num_frames=num_frames, frame_seqlen=frame_seqlen,
                       num_frame_per_block=self.num_frame_per_block, local_attn_size=self.local_attn_size,
                       sink_size=self.sink_size)

    def _embed_inputs(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | list[torch.Tensor],
                      timestep: torch.LongTensor, encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None,
                      mouse_cond: torch.Tensor | None, keyboard_cond: torch.Tensor | None, start_frame: int,
                      keep_block_masks: bool):
        """Returns the tokens, text, image context, ``temb``, its projection, the RoPE tables, the token grid and the
        number of latent frames. ``keep_block_masks`` fills the mask attributes that are still None."""
        if mouse_cond is not None or keyboard_cond is not None:
            assert self.action_config is not None and len(self.action_config) > 0
        if encoder_hidden_states is not None and not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if isinstance(encoder_hidden_states_image, list):
            encoder_hidden_states_image = encoder_hidden_states_image[0] if encoder_hidden_states_image else None

        cond = getattr(getattr(get_forward_context(), "forward_batch", None), "image_latent", None)
        if isinstance(cond, torch.Tensor) and cond.ndim == 5 and hidden_states.ndim == 5:
            # Concatenate this chunk's frames of the image latent along channels, zero-padded past the latent's end.
            num_frames = hidden_states.shape[2]
            cond = cond[:, :, start_frame:start_frame + num_frames]
            pad_frames = num_frames - cond.shape[2]
            if pad_frames > 0:
                cond = torch.cat([cond, cond.new_zeros(*cond.shape[:2], pad_frames, *cond.shape[3:])], dim=2)
            hidden_states = torch.cat([hidden_states, cond.to(dtype=hidden_states.dtype)], dim=1)

        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        grid_sizes = (num_frames // p_t, height // p_h, width // p_w)
        d = self.hidden_size // self.num_attention_heads
        freqs_cos, freqs_sin = get_rotary_pos_embed(
            (grid_sizes[0] * get_sp_world_size(), grid_sizes[1], grid_sizes[2]), self.hidden_size,
            self.num_attention_heads, [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)],
            dtype=torch.float32 if current_platform.is_mps() else torch.float64, rope_theta=10000,
            start_frame=start_frame)
        freqs_cis = (freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device))
        if keep_block_masks:
            for name in ("block_mask", "block_mask_keyboard", "block_mask_mouse"):
                if getattr(self, name) is None:
                    setattr(self, name, self._build_block_mask(name, hidden_states.device, num_frames, grid_sizes))

        hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
        if timestep.dim() == 2:
            timestep = timestep.flatten()
        # Matrix-Game 2.0 has no text stream: the embedder ignores the text and returns None for it.
        temb, timestep_proj, _, image_context = self.condition_embedder(timestep, encoder_hidden_states,
                                                                        encoder_hidden_states_image)
        timestep_proj = timestep_proj.unflatten(1, (6, self.hidden_size)).unflatten(0, (batch_size, grid_sizes[0]))
        return (hidden_states, encoder_hidden_states, image_context, temb, timestep_proj, freqs_cis, grid_sizes,
                num_frames)

    def _project_output(self, hidden_states: torch.Tensor, temb: torch.Tensor,
                        grid_sizes: tuple[int, int, int]) -> torch.Tensor:
        temb = temb.unflatten(dim=0, sizes=(hidden_states.shape[0], grid_sizes[0])).unsqueeze(2)
        shift, scale = (self.scale_shift_table.unsqueeze(1) + temb).chunk(2, dim=2)
        return self.unpatchify(self.proj_out(self.norm_out(hidden_states, shift, scale)), grid_sizes)

    def _forward_inference(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        kv_cache: dict = None,
        kv_cache_mouse: dict = None,
        kv_cache_keyboard: dict = None,
        crossattn_cache: dict = None,
        current_start: int = 0,
        cache_start: int = 0,
        start_frame: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states, text, context, temb, timestep_proj, freqs_cis, grid_sizes, num_frames = self._embed_inputs(
            hidden_states, encoder_hidden_states, timestep, encoder_hidden_states_image, mouse_cond, keyboard_cond,
            start_frame, keep_block_masks=False)
        if context is None:
            context = text
        block_kwargs = {
            name: self._build_block_mask(name, hidden_states.device, num_frames, grid_sizes)
            for name in ("block_mask", "block_mask_keyboard", "block_mask_mouse")
        }
        for index, block in enumerate(self.blocks):
            causal_kwargs = {
                "kv_cache": None if kv_cache is None else kv_cache[index],
                "kv_cache_mouse": kv_cache_mouse[index] if kv_cache_mouse else None,
                "kv_cache_keyboard": kv_cache_keyboard[index] if kv_cache_keyboard else None,
                "crossattn_cache": crossattn_cache[index] if crossattn_cache else None,
                "current_start": current_start,
                "cache_start": cache_start,
                "num_frame_per_block": kwargs.get("num_frame_per_block", self.num_frame_per_block),
            }
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, **causal_kwargs)
            else:
                hidden_states = block(hidden_states, context, timestep_proj, freqs_cis, grid_sizes=grid_sizes,
                                      mouse_cond=mouse_cond, keyboard_cond=keyboard_cond,
                                      use_rope_keyboard=self.use_rope_keyboard, **block_kwargs, **causal_kwargs)
        return self._project_output(hidden_states, temb, grid_sizes)

    def _forward_train(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        mouse_cond: torch.Tensor | None = None,
        keyboard_cond: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states, _, context, temb, timestep_proj, freqs_cis, grid_sizes, _ = self._embed_inputs(
            hidden_states, encoder_hidden_states, timestep, encoder_hidden_states_image, mouse_cond, keyboard_cond, 0,
            keep_block_masks=True)
        block_kwargs = dict(block_mask=self.block_mask, grid_sizes=grid_sizes, mouse_cond=mouse_cond,
                            keyboard_cond=keyboard_cond, block_mask_mouse=self.block_mask_mouse,
                            block_mask_keyboard=self.block_mask_keyboard, num_frame_per_block=self.num_frame_per_block,
                            use_rope_keyboard=self.use_rope_keyboard)
        for block in self.blocks:
            args = (hidden_states, context, timestep_proj, freqs_cis)
            crossattn_cache = {"is_init": False}
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, *args, crossattn_cache=crossattn_cache,
                                                                  **block_kwargs)
            else:
                hidden_states = block(*args, crossattn_cache=crossattn_cache, **block_kwargs)
        return self._project_output(hidden_states, temb, grid_sizes)

    def forward(self, *args, **kwargs):
        if kwargs.get("kv_cache") is not None:
            return self._forward_inference(*args, **kwargs)
        return self._forward_train(*args, **kwargs)

    def unpatchify(self, x: torch.Tensor, grid_sizes: tuple[int, int, int]) -> torch.Tensor:
        return unpatchify_tokens(x[:, :math.prod(grid_sizes)], grid_sizes, self.patch_size)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.patch_embedding.proj.weight.flatten(1))
        for m in self.condition_embedder.time_embedder.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.proj_out.weight)

        for block in self.blocks:
            if block.action_model is None:
                continue
            try:
                for name in ("proj_mouse", "proj_keyboard"):
                    proj = getattr(block.action_model, name)
                    nn.init.zeros_(proj.weight)
                    if proj.bias is not None:
                        nn.init.zeros_(proj.bias)
            except AttributeError:
                pass
