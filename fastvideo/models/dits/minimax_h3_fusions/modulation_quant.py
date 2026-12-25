# SPDX-License-Identifier: Apache-2.0
"""Exact residual modulation fused with NVFP4 activation preparation."""
import torch
import triton
import triton.language as tl

from .modulation import (
    _load_row,
    _modulate_row,
    _num_warps,
    _require_forward_only,
    _require_triton_cuda,
    _row_addressable,
    _validate_contract,
    _validate_residual_branch,
)
from .swiglu_quant import _nvfp4_row, _nvfp4_scale_index


@triton.jit
def _modulate_quant(hidden_out_ptr, Q, S, SF, residual_ptr, branch_ptr, gate_ptr, weight_ptr, scale_ptr, shift_ptr,
                    index_ptr, n_cols, n_index, eps, stride_input_row, stride_gate_row, stride_scale_row,
                    stride_shift_row, BLOCK: tl.constexpr, WIDTH: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
                    ROUND_RESIDUAL: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    input_offsets = row * stride_input_row + cols
    table_row = tl.load(index_ptr + row % n_index).to(tl.int64)
    hidden = _load_row(residual_ptr, input_offsets, mask)
    if ADD_RESIDUAL:
        branch = _load_row(branch_ptr, input_offsets, mask)
        gate = _load_row(gate_ptr, table_row * stride_gate_row + cols, mask)
        hidden = hidden + gate * branch
        tl.store(hidden_out_ptr + input_offsets, hidden.to(hidden_out_ptr.dtype.element_ty), mask=mask)
    if ROUND_RESIDUAL:
        hidden = hidden.to(tl.bfloat16).to(tl.float32)
    output = _modulate_row(hidden, cols, mask, table_row, weight_ptr, scale_ptr, shift_ptr, n_cols, eps,
                           stride_scale_row, stride_shift_row)
    y = tl.where(mask, output.to(tl.bfloat16).to(tl.float32), 0.0)
    packed, sf8 = _nvfp4_row(y, tl.load(SF), BLOCK)
    qc = tl.arange(0, BLOCK // 2)
    tl.store(Q + row * (WIDTH // 2) + qc, packed, qc < WIDTH // 2)
    group = tl.arange(0, BLOCK // 16)
    tl.store(S + _nvfp4_scale_index(row, group, WIDTH), sf8.to(tl.uint8, bitcast=True), group < WIDTH // 16)


def _launch(residual: torch.Tensor, branch: torch.Tensor | None, gate: torch.Tensor | None, weight: torch.Tensor,
            scale: torch.Tensor, shift: torch.Tensor, index: torch.Tensor, eps: float, global_scale: torch.Tensor,
            round_residual: bool = False) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    width = residual.shape[-1]
    if residual.dtype != torch.bfloat16 or width % 64:
        raise ValueError("NVFP4 modulation requires BF16 with a width divisible by 64")
    if global_scale.numel() != 1 or global_scale.dtype != torch.float32 or global_scale.device != residual.device:
        raise ValueError("NVFP4 modulation requires a scalar FP32 scale on the input device")
    flat = residual.reshape(-1, width).contiguous()
    scale, shift = _row_addressable(scale), _row_addressable(shift)
    rows, add_residual = flat.shape[0], branch is not None
    if add_residual:
        branch, gate, hidden = branch.reshape(-1, width).contiguous(), _row_addressable(gate), torch.empty_like(flat)
    else:
        branch, gate, hidden = flat, scale, flat  # Pointers the kernel does not touch.
    codes = torch.empty((rows, width // 2), dtype=torch.uint8, device=flat.device)
    scales = torch.zeros((triton.cdiv(rows, 128) * 128, width // 16), dtype=torch.uint8, device=flat.device)
    block = triton.next_power_of_2(width)
    _modulate_quant[(rows,)](
        hidden, codes, scales, global_scale, flat, branch, gate, weight.contiguous(), scale, shift, index.contiguous(),
        width, index.numel(), eps, flat.stride(0), gate.stride(0), scale.stride(0), shift.stride(0),
        BLOCK=block, WIDTH=width, ADD_RESIDUAL=add_residual, ROUND_RESIDUAL=round_residual, num_warps=_num_warps(block),
    )
    return hidden, (codes, scales, global_scale)


def residual_modulate_quantize_nvfp4(
    residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
    scale: torch.Tensor, shift: torch.Tensor, index: torch.Tensor, eps: float,
    global_scale: torch.Tensor,
    *, round_residual_before_norm: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Return the updated residual and packed FP4 modulated activation.

    The FP32 residual participates in RMSNorm before its BF16 output cast,
    matching the existing fused residual/modulation kernel exactly. The
    modulated activation is rounded to BF16 before FP4 preparation.
    Across transformer blocks, round the residual to BF16 before RMSNorm too,
    preserving the separate block output's rounding boundary.
    """
    _validate_residual_branch(residual, branch)
    _validate_contract(residual, weight, (gate, scale, shift), index, eps)
    _require_forward_only(residual, branch, gate, weight, scale, shift)
    _require_triton_cuda(residual)
    hidden, packed = _launch(residual, branch, gate, weight, scale, shift, index, eps, global_scale,
                             round_residual_before_norm)
    return hidden.view_as(residual), packed


def modulate_quantize_nvfp4(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
    index: torch.Tensor, eps: float, global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm and row-indexed modulation followed by exact BF16-to-NVFP4 preparation."""
    _validate_contract(x, weight, (scale, shift), index, eps)
    _require_forward_only(x, weight, scale, shift)
    _require_triton_cuda(x)
    return _launch(x, None, None, weight, scale, shift, index, eps, global_scale)[1]
