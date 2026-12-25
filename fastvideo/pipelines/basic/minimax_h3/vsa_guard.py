# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from fastvideo.pipelines.lazy_module import is_lazy_module


def _gate_has_nonzero(gate: Any) -> bool | None:
    """Return True if trained, False if all-zero, or None if offloaded/unpopulated."""
    weight = getattr(gate, "weight", None)
    packed = getattr(gate, "_nvfp4_weight", None)
    if (weight is None or weight.numel() == 0) and packed is not None and packed.numel() > 0:
        # Two E2M1 codes per byte; low 3 bits of each nibble hold the magnitude.
        return bool(((packed & 0x77) != 0).any())
    if weight is None or weight.numel() == 0:
        return None
    return bool((weight != 0).any())


def refuse_zero_initialized_h3_vsa(transformer: Any) -> None:
    if is_lazy_module(transformer) and not transformer.is_materialized:
        return
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        return
    inspected = False
    for block in blocks:
        attn = getattr(block, "attn", None)
        gate = None if attn is None else getattr(attn, "to_gate_compress", None)
        if gate is None:
            continue
        state = _gate_has_nonzero(gate)
        if state is None:
            continue
        inspected = True
        if state:
            return
    if inspected:
        raise RuntimeError(
            "VIDEO_SPARSE_ATTN_H3 is loaded but every to_gate_compress weight is zero. "
            "Load a VSA-trained student or a LoRA that carries gates; dense CompactH3 cannot run VSA."
        )
