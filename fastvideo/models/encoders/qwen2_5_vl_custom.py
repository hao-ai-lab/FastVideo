# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import CrossEntropyLoss
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

try:
    from transformers.cache_utils import SlidingWindowCache
except ImportError:
    # transformers 5.0-5.5 dropped the cache-level class (5.6 restored the name as an alias for
    # StaticCache); there a sliding window is a property of the cache's layers
    # (DynamicSlidingWindowLayer / StaticSlidingWindowLayer), so no cache object can be an
    # instance of it. isinstance() against an empty tuple is always False, which is the right
    # answer there.
    SlidingWindowCache = ()  # type: ignore[assignment,misc]

try:
    from torch.distributed.tensor import Shard
except ImportError:
    Shard = None  # type: ignore[assignment]
    warnings.warn("torch.distributed.tensor.Shard is not available; context-parallel features may be disabled.")

try:
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLVisionConfig
except ImportError:
    warnings.warn("transformers is too old; Qwen2.5-VL config classes are not available.")
    Qwen2_5_VLConfig = dict
    Qwen2_5_VLVisionConfig = dict

from transformers.utils import (
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    is_torchdynamo_compiling,
    logging,
)

if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
    from flash_attn.layers.rotary import apply_rotary_emb
    from transformers.modeling_flash_attention_utils import _flash_attention_forward
else:
    flash_attn_varlen_func = None
    apply_rotary_emb = None
    _flash_attention_forward = None
    warnings.warn(
        "flash_attn_2 not available. Falling back to SDPA attention for Qwen2.5-VL. "
        "Install flash-attn for better performance.",
        RuntimeWarning,
    )

logger = logging.get_logger(__name__)

_SUPPORTED_ATTENTION_IMPLEMENTATIONS = {"flash_attention_2", "sdpa"}


def _normalize_attention_implementation(config):
    """Map HF attention defaults unsupported by this compact model to SDPA.

    Recent Transformers releases may resolve the nested Qwen vision config to
    ``eager`` even when the parent model explicitly requests FlashAttention 2.
    This implementation intentionally provides only FlashAttention 2 and SDPA;
    SDPA is the correct portable fallback for any other resolved value.
    """
    implementation = getattr(config, "_attn_implementation", None)
    if implementation not in _SUPPORTED_ATTENTION_IMPLEMENTATIONS:
        logger.warning_once(
            "Qwen2.5-VL attention implementation %r is unsupported by the FastVideo "
            "Reason1 encoder; using SDPA.",
            implementation,
        )
        config._attn_implementation = "sdpa"
    return config


def _resolve_torch_dtype(dtype, default: torch.dtype = torch.float32) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        normalized = dtype.strip().removeprefix("torch.").lower()
        return {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
        }.get(normalized, default)
    return default


class Qwen2_5_VLMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(self, patch_size=14, temporal_patch_size=2, in_channels=3, embed_dim=1152) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size,
                                           self.patch_size)
        return self.proj(hidden_states.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)


class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta**(torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.dim = dim

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        device = self.inv_freq.device if buffer_device is None else buffer_device
        self.inv_freq = 1.0 / (10000.0**(torch.arange(0, self.dim, 2, dtype=torch.float) / self.dim)).to(device)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen2_5_VLPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = Qwen2RMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.ln_q(x).view(-1, self.hidden_size))

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        pass


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb_flashatt(tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return apply_rotary_emb(tensor.float(), freqs.cos().float(), freqs.sin().float()).type_as(tensor)


def apply_rotary_pos_emb_vision(tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    orig_dtype = tensor.dtype
    tensor = tensor.float()
    cos = freqs.cos().unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
    sin = freqs.sin().unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
    return ((tensor * cos) + (rotate_half(tensor) * sin)).to(orig_dtype)


class _Qwen2_5_VLVisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def _rotated_qkv(self, hidden_states, rotary_pos_emb, apply_rotary):
        q, k, v = self.qkv(hidden_states).reshape(hidden_states.shape[0], 3, self.num_heads,
                                                  -1).permute(1, 0, 2, 3).unbind(0)
        q = apply_rotary(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = apply_rotary(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
        return q, k, v


class Qwen2_5_VLVisionFlashAttention2(_Qwen2_5_VLVisionAttention):
    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None) -> torch.Tensor:
        q, k, v = self._rotated_qkv(hidden_states, rotary_pos_emb, apply_rotary_pos_emb_flashatt)
        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
        return self.proj(attn_output.reshape(hidden_states.shape[0], -1))


class Qwen2_5_VLVisionSdpaAttention(_Qwen2_5_VLVisionAttention):
    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self._rotated_qkv(hidden_states, rotary_pos_emb, apply_rotary_pos_emb_vision)
        attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        for i in range(1, len(cu_seqlens)):
            start, end = cu_seqlens[i - 1], cu_seqlens[i]
            attention_mask[..., start:end, start:end] = True
        attn_output = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                                     attention_mask, dropout_p=0.0)
        return self.proj(attn_output.transpose(0, 1).reshape(seq_length, -1))


QWEN2_5_VL_VISION_ATTENTION_CLASSES = {
    # If FlashAttention2 is not available, transparently fall back to SDPA.
    "flash_attention_2":
    Qwen2_5_VLVisionFlashAttention2 if is_flash_attn_2_available() else Qwen2_5_VLVisionSdpaAttention,
    "sdpa": Qwen2_5_VLVisionSdpaAttention,
}


class Qwen2_5_VLVisionBlock(nn.Module):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.attn = QWEN2_5_VL_VISION_ATTENTION_CLASSES[attn_implementation](config.hidden_size,
                                                                             num_heads=config.num_heads)
        self.mlp = Qwen2_5_VLMLP(config, bias=True)

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens,
                                                  rotary_pos_emb=rotary_pos_emb)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen2_5_VisionTransformerPretrainedModel(nn.Module):
    config_class = Qwen2_5_VLVisionConfig
    _no_split_modules = ["Qwen2_5_VLVisionBlock"]

    def __init__(self, config, parent_torch_dtype=None) -> None:
        super().__init__()
        config = _normalize_attention_implementation(config)
        config_torch_dtype = getattr(config, "torch_dtype", None)
        self.dtype = _resolve_torch_dtype(config_torch_dtype if config_torch_dtype is not None else parent_torch_dtype)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(config.patch_size, config.temporal_patch_size, config.in_channels,
                                                    config.hidden_size)
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(config.hidden_size // config.num_heads // 2)
        self.blocks = nn.ModuleList(
            Qwen2_5_VLVisionBlock(config, config._attn_implementation) for _ in range(config.depth))
        self.merger = Qwen2_5_VLPatchMerger(config.out_hidden_size, config.hidden_size, config.spatial_merge_size)
        self.gradient_checkpointing = False

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        self.rotary_pos_emb.init_weights(buffer_device)

    def rot_pos_emb(self, grid_thw):
        merge = self.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            hw_ids = [
                ids.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten()
                for ids in (hpos_ids, wpos_ids)
            ]
            pos_ids.append(torch.stack(hw_ids, dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        return self.rotary_pos_emb(grid_thw[:, 1:].max())[pos_ids].flatten(1)

    def get_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        window = self.window_size // self.spatial_merge_size // self.patch_size
        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = grid_h // self.spatial_merge_size, grid_w // self.spatial_merge_size
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = window - llm_grid_h % window
            pad_w = window - llm_grid_w % window
            num_windows_h = (llm_grid_h + pad_h) // window
            num_windows_w = (llm_grid_w + pad_w) // window
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(grid_t, num_windows_h, window, num_windows_w, window)
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(grid_t, num_windows_h * num_windows_w, window,
                                                                       window)
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            window_index.append(index_padded[index_padded != -100] + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        return torch.cat(window_index, dim=0), cu_window_seqlens

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode patches; `grid_thw` holds the (temporal, height, width) patch grid of each image or video."""
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        # Select dtype based on the following factors:
        #  - FA2 requires that cu_seqlens_q must have dtype int32
        #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
        # See https://github.com/huggingface/transformers/pull/34852 for more information
        cu_dtype = grid_thw.dtype if torch.jit.is_tracing() else torch.int32
        cu_window_seqlens = torch.unique_consecutive(
            torch.tensor(cu_window_seqlens, device=hidden_states.device, dtype=cu_dtype))

        seq_len, _ = hidden_states.size()
        merged_shape = (seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states.reshape(merged_shape)[window_index].reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(merged_shape)[window_index].reshape(seq_len, -1)
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(dim=0,
                                                                                                     dtype=cu_dtype)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for layer_num, blk in enumerate(self.blocks):
            cu_seqlens_now = cu_seqlens if layer_num in self.fullatt_block_indexes else cu_window_seqlens
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(blk.__call__, hidden_states, cu_seqlens_now,
                                                                  rotary_pos_emb)
            else:
                hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, rotary_pos_emb=rotary_pos_emb)
        return self.merger(hidden_states)[torch.argsort(window_index)]


def _compute_default_rope_parameters(config, device=None, seq_len=None, **kwargs):
    # transformers>=5 removes the "default" entry from ROPE_INIT_FUNCTIONS and
    # moves rope_theta inside rope_parameters; replicate the 4.x default init.
    rope_params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    base = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000.0))
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * getattr(config, "partial_rotary_factor", 1.0))
    inv_freq = 1.0 / (base**(torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
    return inv_freq, 1.0


class Qwen2_5_VLRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, device=None):
        super().__init__()
        rope_scaling = getattr(config, "rope_scaling", None)
        # BC: "rope_type" was originally "type"
        self.rope_type = "default" if rope_scaling is None else rope_scaling.get("rope_type", rope_scaling.get("type"))
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        if self.rope_type in ROPE_INIT_FUNCTIONS:
            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        elif self.rope_type == "default":
            # transformers>=5 drops the "default" entry from ROPE_INIT_FUNCTIONS.
            self.rope_init_fn = _compute_default_rope_parameters
        else:
            raise KeyError(f"Unsupported rope_type '{self.rope_type}'; available: "
                           f"{['default', *ROPE_INIT_FUNCTIONS]}")

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        device = self.inv_freq.device if buffer_device is None else buffer_device
        self.inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)

    def _dynamic_frequency_update(self, position_ids, device):
        raise NotImplementedError("Dynamic frequency update is not implemented for Qwen2_5_VL")

    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)
        # Qwen2_5_VL has different position ids for the temporal/height/width grids, hence the leading 3.
        inv_freq = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq @ position_ids[:, :, None, :].float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        return (cos * self.attention_scaling).to(dtype=x.dtype), (sin * self.attention_scaling).to(dtype=x.dtype)


class Qwen2MLP(Qwen2_5_VLMLP):
    def __init__(self, config):
        super().__init__(config)
        self.config = config

    def forward(self, x):
        return super().forward(x)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections (https://qwenlm.github.io/blog/qwen2-vl/).

    The channel dimension is split into `mrope_section` chunks that are rotated by the temporal, height and width
    positions. Text tokens have three identical positions, so for them this is ordinary 1D rotary embedding.
    """
    mrope_section = list(mrope_section) * 2  # list() because omegaconf's ListConfig cannot be repeated
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep) for (batch, kv_heads, seqlen, head_dim)."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2_5_VLAttention(nn.Module):
    """Manual (non-SDPA) attention, and the base of the FlashAttention and SDPA variants."""

    def __init__(self, config: Qwen2_5_VLConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class.")
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        self.rope_scaling = config.rope_scaling
        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                             f" and `num_heads`: {self.num_heads}).")
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(config=config)

    def init_weights(self):
        self.rotary_emb.init_weights()

    def _rotated_qkv(self, hidden_states, position_embeddings, past_key_value, cache_position):
        """Project, rotate, update the cache and repeat K/V; returns [batch, heads, seq, head_dim] tensors."""
        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = [
            proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(query_states, key_states, cos, sin,
                                                                   self.rope_scaling["mrope_section"])
        if past_key_value is not None:
            # sin, cos and cache_position are specific to RoPE models
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        return (query_states, repeat_kv(key_states, self.num_key_value_groups),
                repeat_kv(value_states, self.num_key_value_groups))

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None):
        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = self._rotated_qkv(hidden_states, position_embeddings, past_key_value,
                                                                   cache_position)
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:  # no matter the length, we just slice it
            attn_weights = attn_weights + attention_mask[:, :, :, :key_states.shape[-2]]

        # Fix precision issues in Qwen2-VL float16 inference
        # Replace inf values with zeros in attention weights to prevent NaN propagation
        if query_states.dtype == torch.float16:
            attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

        # upcast attention to fp32
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)
        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                             f" {attn_output.size()}")
        attn_output = self.o_proj(attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1))
        return attn_output, attn_weights if output_attentions else None, past_key_value


class Qwen2_5_VLFlashAttention2(Qwen2_5_VLAttention):
    """FlashAttention variant; sliding window attention only applies from config.max_window_layers on."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                cp_mesh: DeviceMesh | None = None):
        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = self._rotated_qkv(hidden_states, position_embeddings, past_key_value,
                                                                   cache_position)

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in float16 just to be sure everything works as expected.
        if query_states.dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            # Handle the case where the model is quantized
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype
            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}.")
            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        sliding_window = None
        if (self.config.use_sliding_window and getattr(self.config, "sliding_window", None) is not None
                and self.layer_idx >= self.config.max_window_layers):
            sliding_window = self.config.sliding_window
        if cp_mesh is not None:
            raise NotImplementedError(
                "CP is not supported for flash attention2, _flash_attention_forward will produce wrong output if query_states is sharded"
            )
        # FlashAttention expects [batch, seq, heads, head_dim].
        attn_output = _flash_attention_forward(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attention_mask,
            q_len,
            dropout=0.0 if not self.training else self.attention_dropout,
            sliding_window=sliding_window,
            is_causal=self.is_causal,
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )
        attn_output = self.o_proj(attn_output.reshape(bsz, q_len, -1).contiguous())
        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value


class Qwen2_5_VLSdpaAttention(Qwen2_5_VLAttention):
    # Adapted from Qwen2Attention.forward
    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                cp_mesh: DeviceMesh | None = None):
        if output_attentions:
            logger.warning_once(
                "Qwen2_5_VLModel is using Qwen2_5_VLSdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, q_len, _ = hidden_states.size()
        query_states, key_states, value_states = self._rotated_qkv(hidden_states, position_embeddings, past_key_value,
                                                                   cache_position)
        causal_mask = attention_mask
        if attention_mask is not None and attention_mask.ndim == 4:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        # We dispatch to SDPA's Flash Attention or Efficient kernels via this `is_causal` if statement instead of an inline conditional assignment
        # in SDPA to support both torch.compile's dynamic shapes and full graph options. An inline conditional prevents dynamic shapes from compiling.
        # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
        is_causal = True if causal_mask is None and q_len > 1 else False
        if cp_mesh is not None:
            key_states = DTensor.from_local(key_states, cp_mesh, [Shard(2)]).full_tensor()
            value_states = DTensor.from_local(value_states, cp_mesh, [Shard(2)]).full_tensor()
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(attn_output), None, past_key_value


QWEN2_5_VL_ATTENTION_CLASSES = {
    "flash_attention_2": Qwen2_5_VLFlashAttention2,
    "sdpa": Qwen2_5_VLSdpaAttention,
}

# If FlashAttention2 is not available, transparently fall back to SDPA.
if not is_flash_attn_2_available():
    QWEN2_5_VL_ATTENTION_CLASSES["flash_attention_2"] = Qwen2_5_VLSdpaAttention
else:
    # transformers>=5 only resolves the flash-attn functions when the model
    # preloads them via its attention interface; this module bypasses
    # PreTrainedModel, so _flash_attention_forward(implementation=None) raises
    # unless we preload here.
    try:
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
        lazy_import_flash_attention("flash_attention_2")
    except (ImportError, ValueError):
        QWEN2_5_VL_ATTENTION_CLASSES["flash_attention_2"] = Qwen2_5_VLSdpaAttention


class Qwen2_5_VLDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        if config.use_sliding_window and config._attn_implementation != "flash_attention_2":
            logger.warning_once(
                f"Sliding Window Attention is enabled but not implemented for `{config._attn_implementation}`; "
                "unexpected results may be encountered.")
        self.self_attn = QWEN2_5_VL_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                cp_mesh: DeviceMesh | None = None, **kwargs):
        """Returns (hidden_states[, attn_weights][, present_key_value]).

        `cp_mesh` is the device mesh for context parallelism. `kwargs` are ignored; FSDP and similar wrappers
        inject them.
        """
        attn_output, self_attn_weights, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask,
            position_ids,
            past_key_value,
            output_attentions,
            use_cache,
            cache_position,
            position_embeddings,
            cp_mesh=cp_mesh,
        )
        hidden_states = hidden_states + attn_output
        outputs = (hidden_states + self.mlp(self.post_attention_layernorm(hidden_states)), )
        if output_attentions:
            outputs += (self_attn_weights, )
        if use_cache:
            outputs += (present_key_value, )
        return outputs


class Qwen2_5_VLModel(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__()
        self.config = config
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Qwen2_5_VLDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.dtype = config.torch_dtype
        self.cp_mesh = None

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        self.rotary_emb.init_weights(buffer_device)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def set_cp_mesh(self, cp_mesh):
        self.cp_mesh = cp_mesh

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None,
                cache_position=None):
        assert not self.gradient_checkpointing
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (output_hidden_states
                                if output_hidden_states is not None else self.config.output_hidden_states)
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
            use_cache = False
        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch_size, seqlen = hidden_states.shape[0], hidden_states.shape[1]
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past_seen_tokens, past_seen_tokens + seqlen, device=hidden_states.device)
        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, batch_size, -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if self.cp_mesh is None:
            causal_mask = self._update_causal_mask(attention_mask, hidden_states, cache_position, past_key_values,
                                                   output_attentions)
        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        if self.config._attn_implementation == "sdpa":
            causal_mask = torch.full((seqlen, seqlen), float("-inf"), device=hidden_states.device).triu_(1)
            causal_mask = causal_mask.to(hidden_states.dtype)
        if self.cp_mesh is not None:
            start, end = self._seq_range(seqlen)
            position_embeddings = tuple(emb[:, :, start:end, :] for emb in position_embeddings)
            hidden_states = hidden_states[:, start:end, :]
            position_ids = position_ids[:, :, start:end]
            cache_position = cache_position[start:end]
            causal_mask = causal_mask[start:end]
            assert past_key_values is None, "not support cp with past_key_values"

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_cache = None
        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states, )
            if self.gradient_checkpointing and self.training:
                raise NotImplementedError("Gradient checkpointing is not implemented here")
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                cp_mesh=self.cp_mesh,
            )
            hidden_states = layer_outputs[0]
            if use_cache:
                next_cache = layer_outputs[2 if output_attentions else 1]
            if output_attentions:
                all_self_attns += (layer_outputs[1], )
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states, )

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _seq_range(self, seqlen) -> tuple[int, int]:
        if self.cp_mesh is None:
            return (0, seqlen)
        assert seqlen % self.cp_mesh.size() == 0, f"seqlen: {seqlen}, mesh size: {self.cp_mesh.size()}"
        local_seqlen = seqlen // self.cp_mesh.size()
        cp_rank = self.cp_mesh.get_local_rank()
        return (cp_rank * local_seqlen, (cp_rank + 1) * local_seqlen)

    def _update_causal_mask(self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and past_key_values is not None:
                is_padding_right = attention_mask[:, -1].sum().item() != input_tensor.size()[0]
                if is_padding_right:
                    raise ValueError(
                        "You are attempting to perform batched generation with padding_side='right'"
                        " this may lead to unexpected behaviour for Flash Attention version of Qwen2_5_VL. Make sure to "
                        " call `tokenizer.padding_side  = 'left'` before tokenizing the input. ")
            return attention_mask if attention_mask is not None and 0.0 in attention_mask else None

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, (StaticCache, SlidingWindowCache))
        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        sdpa = self.config._attn_implementation == "sdpa" and not output_attentions
        if sdpa and not using_static_cache and AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                sliding_window=self.config.sliding_window,
                is_training=self.training,
        ):
            return None

        dtype, device = input_tensor.dtype, input_tensor.device
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        elif isinstance(attention_mask, torch.Tensor):  # DynamicCache or no cache
            target_length = attention_mask.shape[-1]
        else:
            target_length = past_seen_tokens + sequence_length + 1
        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )
        if sdpa and attention_mask is not None and attention_mask.device.type in ["cuda", "xpu"]:
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, torch.finfo(dtype).min)
        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(attention_mask, sequence_length, target_length, dtype,
                                                              device, cache_position, batch_size, config,
                                                              past_key_values):
        """Create a causal mask of shape `(batch_size, 1, sequence_length, target_length)` from a 2D padding mask.

        With a static cache, `target_length` must be the length of the cache, to account for the part that is not
        filled yet. A 4D `attention_mask` is assumed to be inverted already and is returned as is.
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask
        min_dtype = torch.finfo(dtype).min
        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        target_positions = torch.arange(target_length, device=device)
        masked = target_positions > cache_position.reshape(-1, 1)
        # if we have sliding window, we should not attend to tokens beyond sliding window length, so we mask them out also
        # the check is needed to verify is current checkpoint was trained with sliding window or not
        if config.sliding_window is not None and (not isinstance(past_key_values, SlidingWindowCache)
                                                  or sequence_length > target_length):
            masked |= target_positions <= (cache_position.reshape(-1, 1) - config.sliding_window)
        causal_mask *= masked
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            if attention_mask.shape[-1] > target_length:
                attention_mask = attention_mask[:, :target_length]
            mask_length = attention_mask.shape[-1]
            visible = causal_mask[:, :, :, :mask_length]
            padding_mask = visible + attention_mask[:, None, None, :].to(causal_mask.device) == 0
            causal_mask[:, :, :, :mask_length] = visible.masked_fill(padding_mask, min_dtype)
        return causal_mask


@dataclass
class Qwen2_5_VLCausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None


def _flatten_text_config(config):
    # transformers>=5 stops forwarding text-model attributes (hidden_size,
    # vocab_size, rope_scaling, ...) from the composite Qwen2_5_VLConfig to
    # config.text_config; this module reads them from the top level.
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        for key, value in text_config.to_dict().items():
            if not hasattr(config, key):
                setattr(config, key, value)
    return config


def get_rope_index(model_config, input_ids=None, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None,
                   attention_mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the temporal, height and width position ids of each token.

    Text tokens get three identical, consecutive ids. The tokens of an image or video are numbered by their position in
    the merged patch grid; for videos the temporal id advances by `tokens_per_second * second_per_grid_t` per temporal
    patch. Text that follows a vision span starts at the span's largest id plus 1. With 3 temporal patches of 2x2
    tokens, 25 tokens per second and 2 seconds per patch:

        temporal: [0, 0, 0, 0, 50, 50, 50, 50, 100, 100, 100, 100, 101, 102, ...]
        height:   [0, 0, 1, 1,  0,  0,  1,  1,   0,   0,   1,   1, 101, 102, ...]
        width:    [0, 1, 0, 1,  0,  1,  0,  1,   0,   1,   0,   1, 101, 102, ...]

    The grids are `(num_images_or_videos, 3)` tensors of (temporal, height, width) patch counts, and `attention_mask` is
    1 for tokens to number and 0 for padding.

    Returns `position_ids` of shape `(3, batch_size, sequence_length)` and `mrope_position_deltas`, the offset between
    the next position id and the sequence length, of shape `(batch_size, 1)`.
    """
    return _rope_index(model_config, input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask,
                       range_device=None if input_ids is None else input_ids.device)


def _rope_index(model_config, input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask,
                range_device):
    """Body of `get_rope_index`; the vision and trailing text ranges are built on `range_device`."""
    spatial_merge_size = model_config.vision_config.spatial_merge_size
    image_token_id = model_config.image_token_id
    video_token_id = model_config.video_token_id
    vision_start_token_id = model_config.vision_start_token_id
    if input_ids is None or (image_grid_thw is None and video_grid_thw is None):
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            return position_ids, max_position_ids + 1 - attention_mask.shape[-1]
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)
        position_ids = position_ids.view(1, 1, -1).expand(3, input_ids.shape[0], -1)
        return position_ids, torch.zeros([input_ids.shape[0], 1], device=input_ids.device, dtype=input_ids.dtype)

    device = input_ids.device
    attention_mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask.to(device)
    position_ids = torch.ones(3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=device)
    mrope_position_deltas = []
    image_index, video_index = 0, 0
    for i, row in enumerate(input_ids):
        tokens = row[attention_mask[i] == 1]
        vision_tokens = tokens[torch.argwhere(tokens == vision_start_token_id).squeeze(1) + 1]
        remain_images = (vision_tokens == image_token_id).sum()
        remain_videos = (vision_tokens == video_token_id).sum()
        tokens = tokens.tolist()
        llm_pos_ids_list: list = []
        st = 0
        for _ in range(remain_images + remain_videos):
            ed_image = ed_video = len(tokens) + 1
            if image_token_id in tokens and remain_images > 0:
                ed_image = tokens.index(image_token_id, st)
            if video_token_id in tokens and remain_videos > 0:
                ed_video = tokens.index(video_token_id, st)
            if ed_image < ed_video:
                t, h, w = image_grid_thw[image_index]
                second_per_grid_t = 0
                image_index += 1
                remain_images -= 1
                ed = ed_image
            else:
                t, h, w = video_grid_thw[video_index]
                second_per_grid_t = second_per_grid_ts[video_index] if second_per_grid_ts is not None else 1.0
                video_index += 1
                remain_videos -= 1
                ed = ed_video
            grid_t, grid_h, grid_w = t.item(), h.item() // spatial_merge_size, w.item() // spatial_merge_size
            text_len = ed - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            llm_pos_ids_list.append(torch.arange(text_len, device=device).view(1, -1).expand(3, -1) + st_idx)

            t_index = torch.arange(grid_t, device=range_device).view(-1, 1).expand(-1, grid_h * grid_w)
            t_index = (t_index * second_per_grid_t * model_config.vision_config.tokens_per_second).long().flatten()
            h_index = torch.arange(grid_h, device=range_device).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
            w_index = torch.arange(grid_w, device=range_device).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
            llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
            st = ed + grid_t * grid_h * grid_w

        if st < len(tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            text_len = len(tokens) - st
            llm_pos_ids_list.append(torch.arange(text_len, device=range_device).view(1, -1).expand(3, -1) + st_idx)

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(row))
    return position_ids, torch.tensor(mrope_position_deltas, device=device).unsqueeze(1)


class Qwen2_5_VLForConditionalGenerationSimple(nn.Module):
    _tied_weights_keys = ["lm_head.weight"]
    config_class = Qwen2_5_VLConfig
    _no_split_modules = ["Qwen2VLDecoderLayer", "Qwen2_5_VLVisionBlock"]

    def __init__(self, config):
        super().__init__()
        config = _normalize_attention_implementation(_flatten_text_config(config))
        config.vision_config = _normalize_attention_implementation(config.vision_config)
        self.config = config
        self.visual = Qwen2_5_VisionTransformerPretrainedModel(
            config.vision_config,
            parent_torch_dtype=getattr(config, "torch_dtype", None),
        )
        self.model = Qwen2_5_VLModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.rope_deltas = None

    def init_weights(self, buffer_device: Optional[torch.device] = None):
        self.model.init_weights(buffer_device)
        self.visual.init_weights(buffer_device)

    def can_generate(self):
        return True

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def get_rope_index(self, input_ids=None, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None,
                       attention_mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
        # NOTE: unlike the module-level get_rope_index, this builds ranges on the default device, so CUDA input_ids
        # with images or videos raise a device mismatch unless CUDA is the default device.
        return _rope_index(self.config, input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask,
                           range_device=None)

    def _merge_vision_embeds(self, kind, token_id, input_ids, inputs_embeds, pixel_values, grid_thw):
        """Replace the embeddings of the `kind` ("Image" or "Video") placeholder tokens by vision features."""
        embeds = self.visual(pixel_values.type(self.visual.dtype), grid_thw=grid_thw)
        mask = input_ids == token_id
        n_tokens, n_features = mask.sum().item(), embeds.shape[0]
        if n_tokens != n_features:
            raise ValueError(f"{kind} features and {kind.lower()} tokens do not match: "
                             f"tokens: {n_tokens}, features {n_features}")
        mask = mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        return inputs_embeds.masked_scatter(mask, embeds.to(inputs_embeds.device, inputs_embeds.dtype))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None,
                pixel_values=None, pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None, rope_deltas=None,
                cache_position=None, second_per_grid_ts=None):
        """Labels of -100 are ignored; the loss is only computed for labels in `[0, ..., config.vocab_size]`."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (output_hidden_states
                                if output_hidden_states is not None else self.config.output_hidden_states)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            # This is a trick to handle TP for LLM but no TP for vision encoder, we need to convert DTensor to regular tensor later
            is_inputs_embeds_dtensor = isinstance(inputs_embeds, DTensor)  # This is True for TP>1, False for TP=1
            if is_inputs_embeds_dtensor:
                target_device_mesh = inputs_embeds.device_mesh
                target_placements = inputs_embeds.placements
                inputs_embeds = inputs_embeds.full_tensor()
            if pixel_values is not None:
                inputs_embeds = self._merge_vision_embeds("Image", self.config.image_token_id, input_ids, inputs_embeds,
                                                          pixel_values, image_grid_thw)
            if pixel_values_videos is not None:
                inputs_embeds = self._merge_vision_embeds("Video", self.config.video_token_id, input_ids, inputs_embeds,
                                                          pixel_values_videos, video_grid_thw)
            if is_inputs_embeds_dtensor:
                inputs_embeds = (DTensor.from_local(
                    inputs_embeds,
                    device_mesh=target_device_mesh).redistribute(placements=target_placements).to_local())
            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore.
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if ((cache_position is not None and cache_position[0] == 0) or self.rope_deltas is None
                    or (past_key_values is None or past_key_values.get_seq_length() == 0)):
                position_ids, self.rope_deltas = self.get_rope_index(input_ids, image_grid_thw, video_grid_thw,
                                                                     second_per_grid_ts, attention_mask)
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                position_ids = torch.arange(seq_length, device=inputs_embeds.device).view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    position_ids = position_ids.add(delta.repeat_interleave(batch_size // delta.shape[0], dim=0))
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )
        logits = self.lm_head(outputs[0])
        loss = None
        if labels is not None:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous().view(-1, self.config.vocab_size)
            shift_labels = labels[..., 1:].contiguous().view(-1)
            loss = CrossEntropyLoss()(shift_logits, shift_labels.to(shift_logits.device))
        if not return_dict:
            return (loss, logits) if loss is not None else (logits, )
        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None,
                                      cache_position=None, position_ids=None, use_cache=True, pixel_values=None,
                                      pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None,
                                      second_per_grid_ts=None, **kwargs):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        # Exception 3: with synced GPUs cache_position may go out of bounds, but we only want dummy token in that case.
        #              (we can't check exception 3 while compiling)
        # Exception 4: If input_embeds are passed then slice it through `cache_position`, to keep only the unprocessed tokens and
        # generate the first token for each sequence. Later use the generated Input ids for continuation.
        if past_key_values is not None:
            if inputs_embeds is not None and input_ids.shape[1] == 0:  # Exception 4
                inputs_embeds = inputs_embeds[:, -cache_position.shape[0]:]
            elif inputs_embeds is not None or (  # Exception 1
                    is_torchdynamo_compiling() or cache_position[-1] >= input_ids.shape[1]):  # Exception 3
                input_ids = input_ids[:, -cache_position.shape[0]:]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if cache_position[0] != 0:
            pixel_values = None
            pixel_values_videos = None

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and len(cache_position) == inputs_embeds.shape[1]:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            model_inputs = {"input_ids": input_ids, "inputs_embeds": None}

        if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
            source = input_ids if model_inputs["inputs_embeds"] is None else inputs_embeds
            attention_mask = self.model._prepare_4d_causal_attention_mask_with_cache_position(
                attention_mask,
                sequence_length=source.shape[1],
                target_length=past_key_values.get_max_cache_shape(),
                dtype=self.lm_head.weight.dtype,
                device=source.device,
                cache_position=cache_position,
                batch_size=source.shape[0],
                config=self.config,
                past_key_values=past_key_values,
            )

        model_inputs.update({
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "pixel_values_videos": pixel_values_videos,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "cache_position": cache_position,
            "second_per_grid_ts": second_per_grid_ts,
        })
        return model_inputs


__all__ = ["Qwen2_5_VLForConditionalGenerationSimple"]
