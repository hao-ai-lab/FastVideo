from __future__ import annotations

import inspect
from collections.abc import Callable

import torch

from fastvideo.attention.utils.fa4_env_cache import invalidate_fa4_jit_caches_on_env_change
from fastvideo.logger import init_logger
from fastvideo.platforms import current_platform

logger = init_logger(__name__)

if not torch.cuda.is_available():
    # This error will be caught in flash_attn.py or flash_attn_no_pad.py
    raise ImportError("flash_attn.cute is only available on CUDA devices; this error must be handled internally")

try:
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd
except ImportError:
    # flash_attn.cute (FA4) is simply not installed -- expected on builds without it; callers handle the ImportError
    # (the FASTVIDEO_FA4 gate in flash_attn.py raises, the FP4 probe treats FA4 as unavailable).
    raise
except Exception as e:
    # flash_attn.cute IS installed but failed to import -- almost always an nvidia-cutlass-dsl (CuTe DSL) version
    # skew, e.g. "module 'cutlass.cute.core' has no attribute 'ThrMma'" (an AttributeError, not ImportError). This is
    # fixable by pinning a compatible nvidia-cutlass-dsl, so warn loudly, then re-raise as ImportError so callers can
    # handle it uniformly.
    logger.warning(
        "flash_attn.cute (FA4) is installed but failed to import (%r). "
        "This is usually an nvidia-cutlass-dsl version mismatch -- pin a "
        "compatible nvidia-cutlass-dsl to restore FA4.", e)
    raise ImportError(f"flash_attn.cute (FA4) import failed: {e!r}") from e

# flash_attn.cute builds differ in which optional kwargs the varlen kernels take: some accept
# max_seqlen_q/max_seqlen_k (and size the grid from them), older ones reject them. Forward an
# optional kwarg only when the installed kernel declares it.
_FWD_PARAMS = frozenset(inspect.signature(_flash_attn_fwd).parameters)
_BWD_PARAMS = frozenset(inspect.signature(_flash_attn_bwd).parameters)
_FWD_FIXED = dict(window_size_left=None, window_size_right=None, softcap=0.0, num_splits=1, pack_gqa=None)


def _accepted(params: frozenset[str], **kwargs) -> dict:
    return {name: value for name, value in kwargs.items() if name in params}


# The block-scaled NVFP4 forward (the mSFQ/mSFK scale-factor tensors) only exists in the
# hao-ai-lab/flash-attention-fp4 fork; the upstream FA4 build the repo's flash-attn-4 pin
# installs accepts neither kwarg. Probe the signature so callers gate the FP4 paths on the
# kernel actually installed, not on flash_attn.cute merely importing.
_FP4_FORWARD_KWARGS = ("mSFQ", "mSFK")


def fp4_forward_available() -> bool:
    """The installed flash_attn.cute accepts the NVFP4 block-scaled forward."""
    return all(name in _FWD_PARAMS for name in _FP4_FORWARD_KWARGS)


try:
    # FA2 serves the calls FA4 cute cannot on pre-sm90 GPUs (backward, GQA).
    # Optional so FA4-only installs can still import this module.
    from flash_attn import flash_attn_func as _flash_attn_2_func
    from flash_attn import flash_attn_varlen_func as _flash_attn_2_varlen_func
except ImportError:
    _flash_attn_2_func = _flash_attn_2_varlen_func = None

# Dynamo unwraps functools caches, so keep this cache inside the opaque helper.
_SM90_OR_NEWER_BY_DEVICE: dict[int, bool] = {}

# FA4's JIT cache key ignores its FA4_*/FA_* env knobs; the custom-op impls below run eagerly, so guard there.
_FA4_KERNEL_OBJECTS = (_flash_attn_fwd, _flash_attn_bwd)


def _guard_fa4_jit_cache() -> None:
    invalidate_fa4_jit_caches_on_env_change(_FA4_KERNEL_OBJECTS)


def _check_dropout(dropout_p: float) -> None:
    if dropout_p != 0.0:
        raise NotImplementedError(f"flash_attn.cute does not support dropout (got dropout_p={dropout_p})")


@torch.compiler.assume_constant_result
def _sm90_or_newer(device_id: int) -> bool:
    if device_id not in _SM90_OR_NEWER_BY_DEVICE:
        _SM90_OR_NEWER_BY_DEVICE[device_id] = current_platform.has_device_capability(90, device_id)
    return _SM90_OR_NEWER_BY_DEVICE[device_id]


def _use_fa2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    device_id = q.device.index
    assert device_id is not None
    if _sm90_or_newer(device_id):
        return False
    # Pre-sm90 FA4 cute limitations, both served by FA2 (deterministic capability gate, not a runtime fallback):
    #   * the backward asserts sm90+ (L40S/sm_89 dies on its arch check);
    #   * GQA fails CuTeDSL JIT in pack_gqa ("ValueError: Operation creation failed", observed on sm_89 with LTX2).
    return q.shape[-2] != k.shape[-2] or (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))


def _fa2_or_raise(fa2_func: Callable | None) -> Callable:
    if fa2_func is None:
        raise RuntimeError("this attention call cannot run on FA4 cute below sm90 (its backward and "
                           "GQA support require sm90+) and flash-attn 2, which serves it there, is "
                           "not installed.")
    return fa2_func


@torch.library.custom_op("fastvideo::_flash_attn_cute_forward", mutates_args=(), device_types="cuda")
def _flash_attn_cute_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float | None,
                             causal: bool, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _guard_fa4_jit_cache()
    # _flash_attn_fwd returns (out, lse) on its empty-sequence early path but (out, lse, p, row_max) on the main path
    # at the pinned FA4 cute ref; take the first two so both arities work.
    # AOTAutograd executes its compiled forward with detached primals, so FA4 cannot infer from ``requires_grad`` that
    # backward will need LSE. Keep the auxiliary tensor explicit (return_lse=True) in the custom-op contract.
    out, lse = _flash_attn_fwd(q, k, v, softmax_scale=softmax_scale, causal=causal, return_lse=True, **_FWD_FIXED)[:2]
    return out, lse


@torch.library.register_fake("fastvideo::_flash_attn_cute_forward")
def _flash_attn_cute_forward_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float | None,
                                  causal: bool, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seqlen_q, nheads = q.shape[:3]
    out = q.new_empty(batch, seqlen_q, nheads, v.shape[-1])
    return out, q.new_empty(batch, nheads, seqlen_q, dtype=torch.float32)


def _flash_attn_cute_setup_context(ctx: torch.autograd.function.FunctionCtx, inputs, output) -> None:
    q, k, v, ctx.softmax_scale, ctx.causal, ctx.deterministic = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.mark_non_differentiable(lse)


@torch.library.custom_op("fastvideo::_flash_attn_cute_backward", mutates_args=(), device_types="cuda")
def _flash_attn_cute_backward_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                                 grad_out: torch.Tensor, lse: torch.Tensor, softmax_scale: float | None, causal: bool,
                                 deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _flash_attn_bwd(q,
                           k,
                           v,
                           out,
                           grad_out,
                           lse,
                           softmax_scale=softmax_scale,
                           causal=causal,
                           softcap=0.0,
                           window_size_left=None,
                           window_size_right=None,
                           deterministic=deterministic)


@torch.library.register_fake("fastvideo::_flash_attn_cute_backward")
def _flash_attn_cute_backward_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                                   grad_out: torch.Tensor, lse: torch.Tensor, softmax_scale: float | None, causal: bool,
                                   deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _flash_attn_cute_backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor,
                              grad_lse: torch.Tensor | None):
    q, k, v, out, lse = ctx.saved_tensors
    grads = torch.ops.fastvideo._flash_attn_cute_backward(q, k, v, out, grad_out, lse, ctx.softmax_scale, ctx.causal,
                                                          ctx.deterministic)
    return (*grads, None, None, None)


torch.library.register_autograd("fastvideo::_flash_attn_cute_forward",
                                _flash_attn_cute_backward,
                                setup_context=_flash_attn_cute_setup_context)


@torch.library.custom_op("fastvideo::_flash_attn_cute_varlen_forward", mutates_args=(), device_types="cuda")
def _flash_attn_cute_varlen_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens_q: torch.Tensor,
                                    cu_seqlens_k: torch.Tensor, max_seqlen_q: int, max_seqlen_k: int,
                                    softmax_scale: float | None, causal: bool,
                                    deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _guard_fa4_jit_cache()
    out, lse = _flash_attn_fwd(q,
                               k,
                               v,
                               cu_seqlens_q=cu_seqlens_q,
                               cu_seqlens_k=cu_seqlens_k,
                               softmax_scale=softmax_scale,
                               causal=causal,
                               return_lse=True,
                               **_FWD_FIXED,
                               **_accepted(_FWD_PARAMS, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k))[:2]
    return out, lse


@torch.library.register_fake("fastvideo::_flash_attn_cute_varlen_forward")
def _flash_attn_cute_varlen_forward_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens_q: torch.Tensor,
                                         cu_seqlens_k: torch.Tensor, max_seqlen_q: int, max_seqlen_k: int,
                                         softmax_scale: float | None, causal: bool,
                                         deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    total_q, nheads = q.shape[:2]
    return q.new_empty(total_q, nheads, v.shape[-1]), q.new_empty(nheads, total_q, dtype=torch.float32)


def _flash_attn_cute_varlen_setup_context(ctx: torch.autograd.function.FunctionCtx, inputs, output) -> None:
    q, k, v, cu_seqlens_q, cu_seqlens_k, *ctx.scalar_args = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k)
    ctx.mark_non_differentiable(lse)


@torch.library.custom_op("fastvideo::_flash_attn_cute_varlen_backward", mutates_args=(), device_types="cuda")
def _flash_attn_cute_varlen_backward_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                                        grad_out: torch.Tensor, lse: torch.Tensor, cu_seqlens_q: torch.Tensor,
                                        cu_seqlens_k: torch.Tensor, max_seqlen_q: int, max_seqlen_k: int,
                                        softmax_scale: float | None, causal: bool,
                                        deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _flash_attn_bwd(q,
                           k,
                           v,
                           out,
                           grad_out,
                           lse,
                           softmax_scale=softmax_scale,
                           causal=causal,
                           softcap=0.0,
                           cu_seqlens_q=cu_seqlens_q,
                           cu_seqlens_k=cu_seqlens_k,
                           **_accepted(_BWD_PARAMS,
                                       window_size_left=None,
                                       window_size_right=None,
                                       max_seqlen_q=max_seqlen_q,
                                       max_seqlen_k=max_seqlen_k,
                                       deterministic=deterministic))


@torch.library.register_fake("fastvideo::_flash_attn_cute_varlen_backward")
def _flash_attn_cute_varlen_backward_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                                          grad_out: torch.Tensor, lse: torch.Tensor, cu_seqlens_q: torch.Tensor,
                                          cu_seqlens_k: torch.Tensor, max_seqlen_q: int, max_seqlen_k: int,
                                          softmax_scale: float | None, causal: bool,
                                          deterministic: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _flash_attn_cute_varlen_backward(ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor,
                                     grad_lse: torch.Tensor | None):
    q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
    grads = torch.ops.fastvideo._flash_attn_cute_varlen_backward(q, k, v, out, grad_out, lse, cu_seqlens_q,
                                                                 cu_seqlens_k, *ctx.scalar_args)
    return (*grads, None, None, None, None, None, None, None)


torch.library.register_autograd("fastvideo::_flash_attn_cute_varlen_forward",
                                _flash_attn_cute_varlen_backward,
                                setup_context=_flash_attn_cute_varlen_setup_context)


def flash_attn_func(q: torch.Tensor,
                    k: torch.Tensor,
                    v: torch.Tensor,
                    dropout_p: float = 0.0,
                    softmax_scale: float | None = None,
                    causal: bool = False,
                    deterministic: bool = False) -> torch.Tensor:
    """Only returns the output, not the lse."""
    if _use_fa2(q, k, v):
        return _fa2_or_raise(_flash_attn_2_func)(q,
                                                 k,
                                                 v,
                                                 dropout_p=dropout_p,
                                                 softmax_scale=softmax_scale,
                                                 causal=causal,
                                                 deterministic=deterministic)
    _check_dropout(dropout_p)
    return torch.ops.fastvideo._flash_attn_cute_forward(q, k, v, softmax_scale, causal, deterministic)[0]


# FP4 (NVFP4 block-scaled) variant. It needs the mSFQ/mSFK scale-factor tensors that the regular wrapper does not
# expose. We register a separate custom op so that torch.compile can treat the kernel as an opaque boundary (the
# underlying CuTeDSL kernel uses cuda.CUstream which dynamo cannot trace).
@torch.library.custom_op("fastvideo::_flash_attn_cute_fp4_forward", mutates_args=(), device_types="cuda")
def _flash_attn_cute_fp4_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sfq: torch.Tensor,
                                 sfk: torch.Tensor, softmax_scale: float | None, causal: bool) -> torch.Tensor:
    _guard_fa4_jit_cache()
    return _flash_attn_fwd(q, k, v, softmax_scale=softmax_scale, causal=causal, mSFQ=sfq, mSFK=sfk, **_FWD_FIXED)[0]


@torch.library.register_fake("fastvideo::_flash_attn_cute_fp4_forward")
def _flash_attn_cute_fp4_forward_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sfq: torch.Tensor,
                                      sfk: torch.Tensor, softmax_scale: float | None, causal: bool) -> torch.Tensor:
    # q is FP4 packed: shape (batch, seqlen, nheads, headdim/2). The block-scaled kernel always writes a BF16 output
    # with full headdim -- including when V is fp8 e4m3 (pv_mode=fp8), so the fake must not follow V's dtype.
    batch, seqlen_q, nheads = q.shape[:3]
    return v.new_empty(batch, seqlen_q, nheads, v.shape[-1], dtype=torch.bfloat16)


def flash_attn_fp4_func(q: torch.Tensor,
                        k: torch.Tensor,
                        v: torch.Tensor,
                        sfq: torch.Tensor,
                        sfk: torch.Tensor,
                        softmax_scale: float | None = None,
                        causal: bool = False) -> torch.Tensor:
    """FP4 (NVFP4 block-scaled) flash attention. q/k are FP4-packed; v is
    BF16, or fp8 e4m3 as a plain unscaled cast (no mSFV scale factors and no
    v_descale -- the kernel's plain-fp8 PV contract). Output is BF16."""
    return torch.ops.fastvideo._flash_attn_cute_fp4_forward(q, k, v, sfq, sfk, softmax_scale, causal)


def flash_attn_varlen_func(q: torch.Tensor,
                           k: torch.Tensor,
                           v: torch.Tensor,
                           cu_seqlens_q: torch.Tensor,
                           cu_seqlens_k: torch.Tensor,
                           max_seqlen_q: int,
                           max_seqlen_k: int,
                           dropout_p: float = 0.0,
                           softmax_scale: float | None = None,
                           causal: bool = False,
                           deterministic: bool = False) -> torch.Tensor:
    """Only returns the output, not the lse."""
    if _use_fa2(q, k, v):
        return _fa2_or_raise(_flash_attn_2_varlen_func)(q,
                                                        k,
                                                        v,
                                                        cu_seqlens_q,
                                                        cu_seqlens_k,
                                                        max_seqlen_q,
                                                        max_seqlen_k,
                                                        dropout_p=dropout_p,
                                                        softmax_scale=softmax_scale,
                                                        causal=causal,
                                                        deterministic=deterministic)
    _check_dropout(dropout_p)
    return torch.ops.fastvideo._flash_attn_cute_varlen_forward(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                                                               max_seqlen_k, softmax_scale, causal, deterministic)[0]
