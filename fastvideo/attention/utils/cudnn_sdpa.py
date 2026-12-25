# SPDX-License-Identifier: Apache-2.0
"""cuDNN fused scaled-dot-product attention for dense ``[B, S, H, D]`` tensors.

Drop-in alternative to ``flash_attn_func`` for the no-mask, inference-only dense
self-attention call: same precision contract (bf16/fp16 operands, fp32
softmax/accumulation, bf16/fp16 output), but a different reduction order.

The ATen entry point has no shape metadata: it always reads its inputs as
``[B, H, S, D]`` and silently misreads contiguous ``[B, S, H, D]`` tensors, so
every call here presents a BHSD *strided view* through ``transpose(1, 2)``.
Never pass contiguous BSHD to the op directly.
"""

from __future__ import annotations

import torch

# cuDNN's fused attention kernels take fp16/bf16 only; the H3 DiT runs bf16.
_CUDNN_SDPA_DTYPES = (torch.float16, torch.bfloat16)
# cuDNN 9.x fused SDPA supports head sizes up to 128.
_CUDNN_SDPA_MAX_HEAD_DIM = 128

# Older torch builds may not register the op.
_ATEN_CUDNN_SDPA = getattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", None)
if _ATEN_CUDNN_SDPA is not None:
    _ATEN_CUDNN_SDPA = _ATEN_CUDNN_SDPA.default


def cudnn_sdpa_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether the dense cuDNN route can take this Q/K/V triple unchanged.

    Grad-enabled calls stay on the training path, and calls inside a compiled
    region fall through to the backend's traceable FlashAttention route so the
    opt-in never changes what ``torch.compile`` can capture.
    """
    if _ATEN_CUDNN_SDPA is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    # The BHSD view below only describes the intended (B, S, H, D) layout when
    # the caller's heads are head-dim contiguous; require that explicitly.
    return (query.ndim == 4 and query.shape[-1] <= _CUDNN_SDPA_MAX_HEAD_DIM and query.dtype in _CUDNN_SDPA_DTYPES
            and all(t.is_cuda and t.dtype == query.dtype and t.shape == query.shape and t.is_contiguous()
                    for t in (query, key, value)))


def cudnn_sdpa_bshd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    causal: bool = False,
) -> torch.Tensor:
    """Dense scaled-dot-product attention on contiguous ``[B, S, H, D]`` inputs."""
    if _ATEN_CUDNN_SDPA is None:
        raise RuntimeError("torch build does not provide aten::_scaled_dot_product_cudnn_attention")
    output = _ATEN_CUDNN_SDPA(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        None,
        False,
        0.0,
        causal,
        False,
        scale=scale,
    )[0]
    return output.transpose(1, 2).contiguous()
