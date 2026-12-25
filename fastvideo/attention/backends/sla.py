# SPDX-License-Identifier: Apache-2.0
# SLA (Sparse-Linear Attention) backend for FastVideo
# Adapted from TurboDiffusion SLA implementation
#
# Copyright (c) 2025 by SLA team.
# Citation:
# @article{zhang2025sla,
#   title={SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention},
#   author={Jintao Zhang and Haoxu Wang and Kai Jiang and Shuo Yang and Kaiwen Zheng and
#           Haocheng Xi and Ziteng Wang and Hongzhou Zhu and Min Zhao and Ion Stoica and
#           Joseph E. Gonzalez and Jun Zhu and Jianfei Chen},
#   journal={arXiv preprint arXiv:2509.24006},
#   year={2025}
# }

from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from fastvideo.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
)
from fastvideo_kernel.triton_kernels.sla_triton import _attention
from fastvideo.logger import init_logger

logger = init_logger(__name__)

# Optional kernels for SageSLA
SAGESLA_ENABLED = True
try:
    import spas_sage_attn._qattn as qattn
    import spas_sage_attn._fused as fused
    from spas_sage_attn.utils import get_vanilla_qk_quant, block_map_lut_triton
except ImportError:
    SAGESLA_ENABLED = False

SAGE2PP_ENABLED = True
try:
    from spas_sage_attn._qattn import qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
except ImportError:
    SAGE2PP_ENABLED = False


@triton.jit
def compress_kernel(
    X,
    XM,
    L: tl.constexpr,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    idx_l = tl.program_id(0)
    idx_bh = tl.program_id(1)

    offs_l = idx_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, D)

    x_offset = idx_bh * L * D
    xm_offset = idx_bh * ((L + BLOCK_L - 1) // BLOCK_L) * D
    x = tl.load(X + x_offset + offs_l[:, None] * D + offs_d[None, :], mask=offs_l[:, None] < L)

    nx = min(BLOCK_L, L - idx_l * BLOCK_L)
    x_mean = tl.sum(x, axis=0, dtype=tl.float32) / nx
    tl.store(XM + xm_offset + idx_l * D + offs_d, x_mean.to(XM.dtype.element_ty))


def mean_pool(x: torch.Tensor, BLK: int) -> torch.Tensor:
    """Mean pool tensor along sequence dimension with block size BLK."""
    assert x.is_contiguous()

    B, H, L, D = x.shape
    L_BLOCKS = (L + BLK - 1) // BLK
    x_mean = torch.empty((B, H, L_BLOCKS, D), device=x.device, dtype=x.dtype)
    compress_kernel[(L_BLOCKS, B * H)](x, x_mean, L, D, BLK)
    return x_mean


def get_block_map(
    q: torch.Tensor,
    k: torch.Tensor,
    topk_ratio: float,
    BLKQ: int = 64,
    BLKK: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sparse block map of ``[B, H, L, D]`` queries and keys, scored by pooled QK similarity.

    Returns the binary mask ``[B, H, num_q_blocks, num_k_blocks]``, the top-k key block indices per query block and
    the number of key blocks selected (``topk_ratio`` of them).
    """
    arg_k = k - torch.mean(k, dim=-2, keepdim=True)  # smooth-k technique from SageAttention
    pooled_score = mean_pool(q, BLKQ) @ mean_pool(arg_k, BLKK).transpose(-1, -2)

    K = pooled_score.shape[-1]
    topk = min(K, int(topk_ratio * K))
    lut = torch.topk(pooled_score, topk, dim=-1, sorted=False).indices

    sparse_map = torch.zeros_like(pooled_score, dtype=torch.int8)
    sparse_map.scatter_(-1, lut, 1)
    return sparse_map, lut, topk


class SLAAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

    @staticmethod
    def get_name() -> str:
        return "SLA_ATTN"

    @staticmethod
    def get_impl_cls() -> type["SLAAttentionImpl"]:
        return SLAAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["SLAAttentionMetadata"]:
        return SLAAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["SLAAttentionMetadataBuilder"]:
        return SLAAttentionMetadataBuilder


@dataclass
class SLAAttentionMetadata(AttentionMetadata):
    current_timestep: int
    topk_ratio: float = 0.5  # Ratio of key blocks to attend to


class SLAAttentionMetadataBuilder(AttentionMetadataBuilder):

    def __init__(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def build(
        self,
        current_timestep: int,
        topk_ratio: float = 0.5,
        **kwargs: dict[str, Any],
    ) -> SLAAttentionMetadata:
        return SLAAttentionMetadata(current_timestep=current_timestep, topk_ratio=topk_ratio)


class _SLAImplBase(AttentionImpl, nn.Module):
    """State and linear-attention branch shared by the SLA impls: block-sparse attention (pattern chosen by QK
    similarity) plus linear attention through a learnable projection ``proj_l``, which starts at zero."""

    def _setup(self, num_heads: int, head_size: int, causal: bool, softmax_scale: float | None, prefix: str,
               topk_ratio: float, feature_map: str, use_bf16: bool) -> None:
        nn.Module.__init__(self)
        self.num_heads = num_heads
        self.head_size = head_size
        self.softmax_scale = softmax_scale if softmax_scale else head_size**-0.5
        self.causal = causal
        self.prefix = prefix
        self.topk_ratio = topk_ratio
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.proj_l = nn.Linear(head_size, head_size, dtype=torch.float32)

        feature_maps: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "elu": lambda x: F.elu(x) + 1,
            "relu": F.relu,
            "softmax": lambda x: F.softmax(x, dim=-1),
        }
        if feature_map not in feature_maps:
            raise ValueError(f"Unknown feature map: {feature_map}")
        self.feature_map_q = self.feature_map_k = feature_maps[feature_map]

    def _init_weights(self) -> None:
        """Initialize projection weights to zero for residual-like behavior."""
        with torch.no_grad():
            nn.init.zeros_(self.proj_l.weight)
            nn.init.zeros_(self.proj_l.bias)  # type: ignore[arg-type]

    def _calc_linear_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Linear attention (Q @ K^T @ V) / normalizer on ``[B, H, L, D]`` feature-mapped Q and K."""
        kvsum = k.transpose(-1, -2) @ v
        ksum = torch.sum(k, dim=-2, keepdim=True)
        return (q @ kvsum) / (1e-5 + (q * ksum).sum(dim=-1, keepdim=True))

    def _merge_linear(self, o_s: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      dtype: torch.dtype) -> torch.Tensor:
        """Add the projected linear attention to the sparse output; ``[B, H, L, D]`` -> ``[B, L, H, D]``."""
        o_l = self._calc_linear_attention(self.feature_map_q(q).to(self.dtype), self.feature_map_k(k).to(self.dtype), v)
        with torch.amp.autocast('cuda', dtype=self.dtype):
            o_l = self.proj_l(o_l)
        return (o_s + o_l).to(dtype).transpose(1, 2)


class SLAAttentionImpl(_SLAImplBase):
    """SLA attention with learnable linear projection; the block size and top-k defaults match TurboDiffusion."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool = False,
        softmax_scale: float | None = None,
        num_kv_heads: int | None = None,
        prefix: str = "",
        topk_ratio: float = 0.1,
        feature_map: str = "softmax",
        BLKQ: int = 128,
        BLKK: int = 64,
        use_bf16: bool = True,
        **extra_impl_args,
    ) -> None:
        self._setup(num_heads, head_size, causal, softmax_scale, prefix, topk_ratio, feature_map, use_bf16)
        self.BLKQ = BLKQ
        self.BLKK = BLKK
        self._init_weights()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        # [B, L, H, D] -> [B, H, L, D]
        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        topk_ratio = getattr(attn_metadata, 'topk_ratio', self.topk_ratio)
        sparse_map, lut, real_topk = get_block_map(q, k, topk_ratio=topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)

        q, k, v = q.to(self.dtype), k.to(self.dtype), v.to(self.dtype)
        o_s = _attention.apply(q, k, v, sparse_map, lut, real_topk, self.BLKQ, self.BLKK)
        return self._merge_linear(o_s, q, k, v, query.dtype)


class SageSLAAttentionBackend(AttentionBackend):
    """Quantized Sparse-Linear Attention backend using SageAttention kernels."""

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128]

    @staticmethod
    def get_name() -> str:
        return "SAGE_SLA_ATTN"

    @staticmethod
    def get_impl_cls() -> type["SageSLAAttentionImpl"]:
        return SageSLAAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["SLAAttentionMetadata"]:
        return SLAAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["SLAAttentionMetadataBuilder"]:
        return SLAAttentionMetadataBuilder


def _get_cuda_arch(device_index: int) -> str:
    """Get CUDA architecture string for the given device."""
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm{major}{minor}"


class SageSLAAttentionImpl(_SLAImplBase):
    """SageSLA attention using quantized SageAttention kernels: INT8 for Q/K and FP8 for V. Requires spas_sage_attn."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool = False,
        softmax_scale: float | None = None,
        num_kv_heads: int | None = None,
        prefix: str = "",
        topk_ratio: float = 0.5,
        feature_map: str = "softmax",
        use_bf16: bool = True,
        **extra_impl_args,
    ) -> None:
        if not SAGESLA_ENABLED:
            raise ImportError("SageSLA requires spas_sage_attn. "
                              "Install with: uv pip install git+https://github.com/thu-ml/SpargeAttn.git")
        assert head_size in [64, 128], f"SageSLA requires head_size in [64, 128], got {head_size}"
        self._setup(num_heads, head_size, causal, softmax_scale, prefix, topk_ratio, feature_map, use_bf16)
        self._init_weights()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        # [B, L, H, D] -> [B, H, L, D]
        q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
        topk_ratio = getattr(attn_metadata, 'topk_ratio', self.topk_ratio)

        # Block sizes depend on the GPU architecture
        arch = _get_cuda_arch(q.device.index)
        BLKQ, BLKK = (64, 128) if arch == "sm90" else (128, 64)
        sparse_map, _, _ = get_block_map(q, k, topk_ratio=topk_ratio, BLKQ=BLKQ, BLKK=BLKK)

        q, k, v = q.to(self.dtype), k.to(self.dtype), v.to(self.dtype)
        scale = 1.0 / (q.size(-1)**0.5)

        # Quantize Q, K to INT8
        q_int8, q_scale, k_int8, k_scale = get_vanilla_qk_quant(q, k, k.mean(dim=-2, keepdim=True), BLKQ, BLKK)
        lut_triton, valid_block_num = block_map_lut_triton(sparse_map)

        # Quantize V to FP8
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 127) // 128 * 128
        v_transposed_permutted = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
        fused.transpose_pad_permute_cuda(v, v_transposed_permutted, 1)
        v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)
        v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
        fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, 2.25, 1)

        # Sparse attention with quantized kernels
        o_s = torch.empty_like(q)
        if arch == "sm90":
            qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90(
                q_int8, k_int8, v_fp8, o_s, lut_triton, valid_block_num, q_scale, k_scale, v_scale, 1, False, 1, scale)
        else:
            pvthreshold = torch.full((q.shape[-3], ), 1e6, dtype=torch.float32, device=q.device)
            kernel = (qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold
                      if SAGE2PP_ENABLED else
                      qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold)
            kernel(q_int8, k_int8, v_fp8, o_s, lut_triton, valid_block_num, pvthreshold, q_scale, k_scale, v_scale, 1,
                   False, 1, scale, 0)
        return self._merge_linear(o_s, q, k, v, query.dtype)
