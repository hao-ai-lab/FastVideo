# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

QUANT_MODES: dict[str, tuple[str, int, int]] = {
    "nvfp4": ("nvfp4", 16, 4),
    "mxfp8": ("mxfp8", 32, 8),
    "int8": ("affine", 64, 8),
    "int4": ("affine", 64, 4),
}

NVFP4_GLOBAL_SCALE_NUMERATOR = 448.0 * 6.0  # E4M3 max * E2M1 max
BLOCK_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


@dataclass(frozen=True)
class QuantizedWeight:
    weight: Any
    scales: Any
    biases: Any
    mode: str
    group_size: int
    bits: int
    output_scale: float = 1.0

    def matmul(self, x):
        out = mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return out if self.output_scale == 1.0 else out * self.output_scale

    def dequantize(self, dtype=mx.float32):
        dense = mx.dequantize(
            self.weight,
            self.scales,
            self.biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            dtype=dtype,
        )
        return dense if self.output_scale == 1.0 else dense * self.output_scale

    @property
    def nbytes(self) -> int:
        extra = self.biases.nbytes if self.biases is not None else 0
        return self.weight.nbytes + self.scales.nbytes + extra


def quantize_weight(weight, mode: str) -> QuantizedWeight:
    spec = QUANT_MODES.get(mode)
    if spec is None:
        raise ValueError(f"Unknown decoder quantization {mode!r}; choose from {sorted(QUANT_MODES)}.")
    mlx_mode, group_size, bits = spec
    if weight.shape[-1] % group_size != 0:
        raise ValueError(f"Input width {weight.shape[-1]} is not divisible by group size {group_size}.")

    src = weight
    out_scale = 1.0
    if mode == "nvfp4":
        dense = weight.astype(mx.float32)
        amax = float(mx.max(mx.abs(dense)))
        if amax <= 0.0:
            raise ValueError("Cannot NVFP4-quantize an all-zero weight.")
        g_scale = NVFP4_GLOBAL_SCALE_NUMERATOR / amax
        src = dense * g_scale
        out_scale = 1.0 / g_scale

    packed = mx.quantize(src, group_size=group_size, bits=bits, mode=mlx_mode)
    return QuantizedWeight(
        weight=packed[0],
        scales=packed[1],
        biases=packed[2] if len(packed) == 3 else None,
        mode=mlx_mode,
        group_size=group_size,
        bits=bits,
        output_scale=out_scale,
    )


def unswizzle_nvfp4_scales(scale: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Convert FlashInfer 128x4 swizzled NVFP4 scale bytes to row-major (rows, cols)."""
    pr = ((rows + 127) // 128) * 128
    pc = ((cols + 3) // 4) * 4
    if scale.size < pr * pc:
        raise ValueError(f"NVFP4 scales need {pr * pc} bytes, got {scale.size}.")
    blocks = scale.reshape(-1)[: pr * pc].reshape(pr // 128, pc // 4, 32, 4, 4)
    return np.ascontiguousarray(blocks.transpose(0, 3, 2, 1, 4).reshape(pr, pc)[:rows, :cols])


def packed_nvfp4_weight(packed_weight, inv_scale, global_sf) -> QuantizedWeight:
    raw_w = np.ascontiguousarray(np.asarray(packed_weight.view(mx.uint8)))
    rows, cols = raw_w.shape[0], raw_w.shape[1] * 2
    scales = unswizzle_nvfp4_scales(np.asarray(inv_scale.view(mx.uint8)).reshape(-1), rows, cols // 16)
    g_scale = float(global_sf.reshape(-1)[0])
    if not np.isfinite(g_scale) or g_scale <= 0.0:
        raise ValueError(f"Invalid NVFP4 global scale: {g_scale}")
    return QuantizedWeight(mx.array(raw_w).view(mx.uint32), mx.array(scales), None, "nvfp4", 16, 4, 1.0 / g_scale)


def is_block_linear_weight(key: str) -> bool:
    prefix = "decoder.transformer_blocks."
    suffix = ".weight"
    if not (key.startswith(prefix) and key.endswith(suffix)):
        return False
    return key[len(prefix) : -len(suffix)].split(".", 1)[-1] in BLOCK_LINEARS
