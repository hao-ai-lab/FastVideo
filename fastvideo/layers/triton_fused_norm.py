# SPDX-License-Identifier: Apache-2.0
"""Triton-fused (residual +) LayerNorm/RMSNorm + scale/shift for inference.

Collapses the eager chain

    residual_out = residual + x * gate        (or residual + x, or x alone)
    normalized   = LayerNorm(residual_out)    (or RMSNorm(residual_out))
    modulated    = normalized * (1 + scale) + shift        (optional, 1 or 2 pairs)
    ... followed by the caller's .to(orig_dtype) casts ...

into a single kernel with outputs already in the stream dtype, so caller-side
casts become no-ops. All reductions run in fp32 regardless of I/O dtype.

Numerics: eager rounding points are replicated step-for-step. When the gate is a
fp32 tensor, eager type promotion keeps the chain in fp32 with one final round.
When the stream and tensor gate are bf16 (e.g. LTX-2), eager rounds ``x * gate``
and ``residual + prod`` to bf16, so the fused ``residual_out`` is bitwise
identical (``torch.equal``) to eager. Likewise, bf16 ``scale``/``shift`` round
``1 + scale`` and ``norm * (1 + scale)`` through bf16 before adding ``shift``,
leaving the mean/variance reduction order (last-ulp fp32) as the only source of
numerical difference.

Inference-only: callers must gate on ``torch.is_grad_enabled()``; there is no
backward. Enable with FASTVIDEO_ENABLE_FUSED_NORM=1; the default preserves the
eager numerical path. FASTVIDEO_DISABLE_FUSED_NORM=1 overrides the opt-in.
"""

from __future__ import annotations

import torch

import fastvideo.envs as envs
from fastvideo.layers.layernorm import RMSNorm

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only installs
    _HAS_TRITON = False

_SUPPORTED_STREAM_DTYPES = (torch.bfloat16, torch.float32)
_MAX_HIDDEN = 8192

if _HAS_TRITON:

    @triton.jit
    def _round_bf16(val, USE_PTX_BF16: tl.constexpr):
        if USE_PTX_BF16:
            bits = tl.inline_asm_elementwise(
                "cvt.rn.bf16.f32 $0, $1;",
                "=h,r",
                [val],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            )
            return bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
        return val.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _fused_residual_norm_mod_kernel(
        X,
        RES,
        GATE,
        W,
        B,
        SHIFT,
        SCALE,
        SHIFT2,
        SCALE2,
        OUT,
        OUT2,
        RES_OUT,
        S,
        H,
        x_sb,
        x_ss,
        r_sb,
        r_ss,
        g_sb,
        g_ss,
        sh_sb,
        sh_ss,
        sc_sb,
        sc_ss,
        sh2_sb,
        sh2_ss,
        sc2_sb,
        sc2_ss,
        o_sb,
        o_ss,
        o2_sb,
        o2_ss,
        ro_sb,
        ro_ss,
        eps,
        IS_RMS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_GATE_TENSOR: tl.constexpr,
        GATE_BF16: tl.constexpr,
        INTERMEDIATE_ROUND: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        WEIGHT_BF16: tl.constexpr,
        ROUND_AFTER_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_MOD: tl.constexpr,
        MOD_BF16: tl.constexpr,
        HAS_MOD2: tl.constexpr,
        MOD2_BF16: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_PTX_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // S
        s = row % S
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H

        x = tl.load(X + b * x_sb + s * x_ss + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            r = tl.load(RES + b * r_sb + s * r_ss + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE_TENSOR:
                g = tl.load(GATE + b * g_sb + s * g_ss + cols, mask=mask, other=0.0).to(tl.float32)
                prod = x * g
                if OUT_BF16 and GATE_BF16:
                    prod = _round_bf16(prod, USE_PTX_BF16)
                acc = r + prod
            else:
                acc = r + x

            if OUT_BF16:
                if INTERMEDIATE_ROUND:
                    acc = _round_bf16(acc, USE_PTX_BF16)
                tl.store(RES_OUT + b * ro_sb + s * ro_ss + cols, acc.to(tl.bfloat16), mask=mask)
            else:
                tl.store(RES_OUT + b * ro_sb + s * ro_ss + cols, acc, mask=mask)
        else:
            acc = x

        NORM_OUT_BF16: tl.constexpr = INTERMEDIATE_ROUND and OUT_BF16 and (not IS_RMS or not HAS_AFFINE
                                                                           or ROUND_AFTER_WEIGHT)
        if IS_RMS:
            acc_m = tl.where(mask, acc, 0.0)
            var = tl.sum(acc_m * acc_m, axis=0) / H
            xhat = acc * tl.rsqrt(var + eps)
            if INTERMEDIATE_ROUND and OUT_BF16:
                xhat = _round_bf16(xhat, USE_PTX_BF16)
            if HAS_AFFINE:
                w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
                if WEIGHT_BF16 and OUT_BF16:
                    w = _round_bf16(w, USE_PTX_BF16)
                xhat = xhat * w
                if ROUND_AFTER_WEIGHT and INTERMEDIATE_ROUND and OUT_BF16:
                    xhat = _round_bf16(xhat, USE_PTX_BF16)
        else:
            mean = tl.sum(tl.where(mask, acc, 0.0), axis=0) / H
            diff = tl.where(mask, acc - mean, 0.0)
            var = tl.sum(diff * diff, axis=0) / H
            xhat = diff * tl.rsqrt(var + eps)
            if HAS_AFFINE:
                w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
                xhat = xhat * w
                if HAS_BIAS:
                    bias = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
                    xhat = xhat + bias
            if INTERMEDIATE_ROUND and OUT_BF16 and (HAS_MOD or HAS_MOD2):
                xhat = _round_bf16(xhat, USE_PTX_BF16)

        if HAS_MOD:
            sc = tl.load(SCALE + b * sc_sb + s * sc_ss + cols, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(SHIFT + b * sh_sb + s * sh_ss + cols, mask=mask, other=0.0).to(tl.float32)
            if OUT_BF16 and MOD_BF16:
                one_plus_sc = _round_bf16(1.0 + sc, USE_PTX_BF16)
                scaled = xhat * one_plus_sc
                if NORM_OUT_BF16:
                    scaled = _round_bf16(scaled, USE_PTX_BF16)
                y = scaled + sh
            else:
                y = xhat * (1.0 + sc) + sh
        else:
            y = xhat

        if OUT_BF16:
            y_out = _round_bf16(y, USE_PTX_BF16).to(tl.bfloat16) if (HAS_MOD or not NORM_OUT_BF16) else y.to(
                tl.bfloat16)
            tl.store(OUT + b * o_sb + s * o_ss + cols, y_out, mask=mask)
        else:
            tl.store(OUT + b * o_sb + s * o_ss + cols, y, mask=mask)

        if HAS_MOD2:
            sc2 = tl.load(SCALE2 + b * sc2_sb + s * sc2_ss + cols, mask=mask, other=0.0).to(tl.float32)
            sh2 = tl.load(SHIFT2 + b * sh2_sb + s * sh2_ss + cols, mask=mask, other=0.0).to(tl.float32)
            if OUT_BF16 and MOD2_BF16:
                one_plus_sc2 = _round_bf16(1.0 + sc2, USE_PTX_BF16)
                scaled2 = xhat * one_plus_sc2
                if NORM_OUT_BF16:
                    scaled2 = _round_bf16(scaled2, USE_PTX_BF16)
                y2 = scaled2 + sh2
            else:
                y2 = xhat * (1.0 + sc2) + sh2
            if OUT_BF16:
                tl.store(OUT2 + b * o2_sb + s * o2_ss + cols, _round_bf16(y2, USE_PTX_BF16).to(tl.bfloat16), mask=mask)
            else:
                tl.store(OUT2 + b * o2_sb + s * o2_ss + cols, y2, mask=mask)


def fused_norm_enabled() -> bool:
    """Whether the opt-in inference-only Triton norm fusion is active."""
    if not _HAS_TRITON or not envs.FASTVIDEO_ENABLE_FUSED_NORM.get() or envs.FASTVIDEO_DISABLE_FUSED_NORM.get():
        return False
    return not (torch.is_grad_enabled() or torch.compiler.is_compiling())


def _broadcast_strides(t: torch.Tensor, batch: int, seq: int, hidden: int) -> tuple[int, int] | None:
    """(batch_stride, seq_stride) for a [B|1, S|1, H] tensor, or None if unsupported.

    The last dim must equal ``hidden`` exactly: the kernel indexes columns
    ``0..hidden-1`` of every modulation tensor, so a narrower (which eager would
    broadcast) or wider last dim would silently read the wrong elements instead
    of raising.
    """
    if t.dim() != 3 or t.stride(-1) != 1 or t.shape[-1] != hidden:
        return None
    tb, ts, _ = t.shape
    if tb not in (1, batch) or ts not in (1, seq):
        return None
    return (t.stride(0) if tb == batch else 0, t.stride(1) if ts == seq else 0)


def _mod_pair_supported(
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    stream_dtype: torch.dtype,
    batch: int,
    seq: int,
    hidden: int,
    *,
    allow_fp32_promo: bool,
) -> bool:
    if (shift is None) != (scale is None):
        return False
    if shift is None or scale is None:
        return True
    if shift.dtype != scale.dtype:
        return False
    allowed_dtypes = (torch.float32, stream_dtype) if allow_fp32_promo else (stream_dtype, )
    for t in (shift, scale):
        if t.dtype not in allowed_dtypes or not t.is_cuda:
            return False
        if _broadcast_strides(t, batch, seq, hidden) is None:
            return False
    return True


def fused_rmsnorm_supported(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | int = 1,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift2: torch.Tensor | None = None,
    scale2: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    allow_fp32_promo: bool = False,
) -> bool:
    """Eligibility check for functional (residual +) RMSNorm (+ modulation)."""
    if not fused_norm_enabled():
        return False
    if x.dim() != 3 or x.dtype not in _SUPPORTED_STREAM_DTYPES or not x.is_cuda or not x.is_contiguous():
        return False
    batch, seq, hidden = x.shape
    if hidden == 0 or hidden > _MAX_HIDDEN:
        return False
    allowed_aux_dtypes = (torch.float32, x.dtype) if allow_fp32_promo else (x.dtype, )
    if residual is not None:
        if residual.shape != x.shape or residual.dtype != x.dtype or not residual.is_cuda or not residual.is_contiguous(
        ):
            return False
        if isinstance(gate, torch.Tensor):
            if gate.dtype not in allowed_aux_dtypes or not gate.is_cuda:
                return False
            if _broadcast_strides(gate, batch, seq, hidden) is None:
                return False
        elif not isinstance(gate, int) or isinstance(gate, bool) or gate != 1:
            return False
    elif not isinstance(gate, int) or isinstance(gate, bool) or gate != 1:
        return False
    if weight is not None:
        if weight.dim() != 1 or weight.shape[0] != hidden or not weight.is_cuda or not weight.is_contiguous():
            return False
        if weight.dtype not in (torch.float32, x.dtype):
            return False
    if not _mod_pair_supported(shift, scale, x.dtype, batch, seq, hidden, allow_fp32_promo=allow_fp32_promo):
        return False
    if not _mod_pair_supported(shift2, scale2, x.dtype, batch, seq, hidden, allow_fp32_promo=allow_fp32_promo):
        return False
    return not (shift2 is not None and shift is None)


def fused_path_supported(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: torch.nn.Module,
) -> bool:
    """Cheap eligibility check for ScaleResidualLayerNormScaleShift; False falls back to eager."""
    if not fused_norm_enabled():
        return False
    if residual.dim() != 3 or residual.shape != x.shape:
        return False
    batch, seq, hidden = residual.shape
    if isinstance(norm, torch.nn.LayerNorm):
        if norm.normalized_shape != (hidden, ):
            return False
        weight = norm.weight
    elif isinstance(norm, RMSNorm):
        if norm.hidden_size != hidden or norm.variance_size_override is not None:
            return False
        weight = norm.weight if norm.has_weight else None
    else:
        return False
    return fused_rmsnorm_supported(
        x,
        residual=residual,
        gate=gate,
        shift=shift,
        scale=scale,
        weight=weight,
        allow_fp32_promo=True,
    )


def _launch_fused_norm(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    gate: torch.Tensor | int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    shift2: torch.Tensor | None,
    scale2: torch.Tensor | None,
    eps: float,
    is_rms: bool,
    round_after_weight: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    batch, seq, hidden = x.shape
    stream_dtype = x.dtype
    out = torch.empty_like(x)
    has_res = residual is not None
    res_out = torch.empty_like(x) if has_res else None
    has_mod = shift is not None and scale is not None
    has_mod2 = shift2 is not None and scale2 is not None
    out2 = torch.empty_like(x) if has_mod2 else None

    gate_is_tensor = has_res and isinstance(gate, torch.Tensor)
    gate_bf16 = gate_is_tensor and gate.dtype == torch.bfloat16  # type: ignore[union-attr]
    # Eager promotion keeps the residual+norm chain in fp32 only when a fp32
    # tensor gate promotes the residual sum; otherwise bf16 intermediates round.
    intermediate_round = (not gate_is_tensor
                          or gate.dtype == stream_dtype) and stream_dtype == torch.bfloat16  # type: ignore[union-attr]

    if has_res:
        assert residual is not None and res_out is not None
        res_arg = residual
        res_out_arg = res_out
        r_sb, r_ss = residual.stride(0), residual.stride(1)
        ro_sb, ro_ss = res_out.stride(0), res_out.stride(1)
    else:
        res_arg = res_out_arg = x
        r_sb = r_ss = ro_sb = ro_ss = 0

    if gate_is_tensor:
        assert isinstance(gate, torch.Tensor)
        g_sb, g_ss = _broadcast_strides(gate, batch, seq, hidden)  # type: ignore[misc]
        gate_arg = gate
    else:
        g_sb = g_ss = 0
        gate_arg = x

    if has_mod:
        assert shift is not None and scale is not None
        sh_sb, sh_ss = _broadcast_strides(shift, batch, seq, hidden)  # type: ignore[misc]
        sc_sb, sc_ss = _broadcast_strides(scale, batch, seq, hidden)  # type: ignore[misc]
        shift_arg, scale_arg = shift, scale
        mod_bf16 = shift.dtype == torch.bfloat16
    else:
        sh_sb = sh_ss = sc_sb = sc_ss = 0
        shift_arg = scale_arg = x
        mod_bf16 = False

    if has_mod2:
        assert shift2 is not None and scale2 is not None and out2 is not None
        sh2_sb, sh2_ss = _broadcast_strides(shift2, batch, seq, hidden)  # type: ignore[misc]
        sc2_sb, sc2_ss = _broadcast_strides(scale2, batch, seq, hidden)  # type: ignore[misc]
        shift2_arg, scale2_arg, out2_arg = shift2, scale2, out2
        o2_sb, o2_ss = out2.stride(0), out2.stride(1)
        mod2_bf16 = shift2.dtype == torch.bfloat16
    else:
        sh2_sb = sh2_ss = sc2_sb = sc2_ss = o2_sb = o2_ss = 0
        shift2_arg = scale2_arg = out2_arg = x
        mod2_bf16 = False

    has_affine = weight is not None
    weight_bf16 = has_affine and weight.dtype == torch.bfloat16  # type: ignore[union-attr]
    has_bias = bias is not None

    block_h = triton.next_power_of_2(hidden)
    num_warps = 4 if block_h <= 2048 else 8
    use_ptx_bf16 = (stream_dtype == torch.bfloat16 and torch.version.hip is None
                    and torch.cuda.get_device_capability(x.device)[0] >= 8)

    _fused_residual_norm_mod_kernel[(batch * seq, )](
        x,
        res_arg,
        gate_arg,
        weight if has_affine else x,
        bias if has_bias else x,
        shift_arg,
        scale_arg,
        shift2_arg,
        scale2_arg,
        out,
        out2_arg,
        res_out_arg,
        seq,
        hidden,
        x.stride(0),
        x.stride(1),
        r_sb,
        r_ss,
        g_sb,
        g_ss,
        sh_sb,
        sh_ss,
        sc_sb,
        sc_ss,
        sh2_sb,
        sh2_ss,
        sc2_sb,
        sc2_ss,
        out.stride(0),
        out.stride(1),
        o2_sb,
        o2_ss,
        ro_sb,
        ro_ss,
        eps,
        IS_RMS=is_rms,
        HAS_RESIDUAL=has_res,
        HAS_GATE_TENSOR=gate_is_tensor,
        GATE_BF16=gate_bf16,
        INTERMEDIATE_ROUND=intermediate_round,
        HAS_AFFINE=has_affine,
        WEIGHT_BF16=weight_bf16,
        ROUND_AFTER_WEIGHT=round_after_weight,
        HAS_BIAS=has_bias,
        HAS_MOD=has_mod,
        MOD_BF16=mod_bf16,
        HAS_MOD2=has_mod2,
        MOD2_BF16=mod2_bf16,
        OUT_BF16=stream_dtype == torch.bfloat16,
        USE_PTX_BF16=use_ptx_bf16,
        BLOCK_H=block_h,
        num_warps=num_warps,
    )
    return out, out2, res_out


def fused_residual_norm_mod(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused kernel for ScaleResidualLayerNormScaleShift.

    Caller must have checked fused_path_supported(). Returns
    (modulated_or_normalized, residual_out), both in the stream dtype.
    """
    if isinstance(norm, RMSNorm):
        is_rms = True
        weight = norm.weight if norm.has_weight else None
        bias = None
        eps = norm.variance_epsilon
        round_after_weight = weight is not None and weight.dtype == torch.bfloat16
    else:
        assert isinstance(norm, torch.nn.LayerNorm)
        is_rms = False
        weight = norm.weight
        bias = norm.bias
        eps = norm.eps
        round_after_weight = False
    out, _, res_out = _launch_fused_norm(
        x,
        residual=residual,
        gate=gate,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        shift2=None,
        scale2=None,
        eps=eps,
        is_rms=is_rms,
        round_after_weight=round_after_weight,
    )
    assert res_out is not None
    return out, res_out


def fused_rmsnorm_mod(
    x: torch.Tensor,
    *,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused functional RMSNorm(x, eps, weight) [* (1 + scale) + shift]."""
    out, _, _ = _launch_fused_norm(
        x,
        residual=None,
        gate=1,
        weight=weight,
        bias=None,
        shift=shift,
        scale=scale,
        shift2=None,
        scale2=None,
        eps=eps,
        is_rms=True,
    )
    return out


def fused_residual_rmsnorm_mod(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int = 1,
    *,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused (residual + x * gate) + RMSNorm [+ (1 + scale) + shift]."""
    out, _, res_out = _launch_fused_norm(
        x,
        residual=residual,
        gate=gate,
        weight=weight,
        bias=None,
        shift=shift,
        scale=scale,
        shift2=None,
        scale2=None,
        eps=eps,
        is_rms=True,
    )
    assert res_out is not None
    return out, res_out


def fused_residual_rmsnorm_dual_mod(
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor | int,
    shift1: torch.Tensor,
    scale1: torch.Tensor,
    shift2: torch.Tensor,
    scale2: torch.Tensor,
    *,
    eps: float = 1e-6,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused (residual + x * gate) + RMSNorm + two (shift, scale) modulations."""
    out1, out2, res_out = _launch_fused_norm(
        x,
        residual=residual,
        gate=gate,
        weight=weight,
        bias=None,
        shift=shift1,
        scale=scale1,
        shift2=shift2,
        scale2=scale2,
        eps=eps,
        is_rms=True,
    )
    assert out2 is not None and res_out is not None
    return out1, out2, res_out
