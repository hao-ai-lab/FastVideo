# SPDX-License-Identifier: Apache-2.0
"""torch.compile-traceable wrapper for the FA2/FA3/FA4 default attention path.

The external FA2/FA3 ``flash_attn_func`` breaks the dynamo graph at every call, which fragments the
compiled region and blocks CUDA-graph capture. Wrapping it in a custom op makes it an opaque but
traceable node. The kernel still runs eager inside the op (flash-attn must run eager), so numerics are
unchanged. FA4/cute is already a custom op (`fastvideo.attention.utils.flash_attn_cute`).

Autograd: the FA2 op registers a backward, so training goes through the op. The FA3 op has none (FA3's
private backward signature is not validated on a Hopper box yet), so grad-enabled FA3 calls bypass it.
"""

import importlib.util

import torch

from fastvideo import envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

# Keep this precedence (FA4/cute, FA3, FA2) in sync with `attention/utils/flash_attn_no_pad.py`: the two
# probes must agree. FA4 is explicit opt-in via FASTVIDEO_FA4=1: its CuTeDSL kernels JIT-compile per
# shape family and can fail at runtime on some arch/shape combinations, so it is never auto-selected.
if envs.FASTVIDEO_FA4.get():
    try:
        from fastvideo.attention.utils.flash_attn_cute import flash_attn_func
    except ImportError as e:
        raise RuntimeError(f"FASTVIDEO_FA4=1 but flash_attn.cute (FA4) is not usable ({e}); "
                           "fix the FA4 install (see the flash-attn-4 pin in pyproject.toml) "
                           "or unset FASTVIDEO_FA4.") from e
    fa_version = "4"
else:
    try:
        from flash_attn_interface import flash_attn_func as flash_attn_3_func

        # flash_attn 3 no longer has a different API, see following commit:
        # https://github.com/Dao-AILab/flash-attention/commit/ed209409acedbb2379f870bbd03abce31a7a51b7
        flash_attn_func = flash_attn_3_func
        fa_version = "3"
    except ImportError:
        from flash_attn import flash_attn_func as flash_attn_2_func
        flash_attn_func = flash_attn_2_func
        fa_version = "2"
    try:
        if importlib.util.find_spec("flash_attn.cute") is not None:
            logger.info("flash_attn.cute (FA4) is installed but not enabled; "
                        "set FASTVIDEO_FA4=1 to use it for inference.")
    except ImportError:
        pass

if fa_version == "2":
    # The op covers only q/k/v + softmax_scale + causal. The wrapper's signature is the contract: any extra
    # kwarg (dropout_p, window_size, ...) raises TypeError at the call site instead of being lost silently.
    from flash_attn.flash_attn_interface import _flash_attn_backward as _fa2_backward
    _fa_default = flash_attn_func

    @torch.library.custom_op(
        "fastvideo::_flash_attn_default_forward",
        mutates_args=(),
        device_types="cuda",
    )
    def _flash_attn_default_forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # return_attn_probs=True also returns softmax_lse, which the backward needs, and S_dmask, the
        # dropout mask (always None here since dropout_p is fixed at 0).
        out, softmax_lse, _ = _fa_default(q, k, v, softmax_scale=softmax_scale, causal=causal, return_attn_probs=True)
        return out, softmax_lse

    @torch.library.register_fake("fastvideo::_flash_attn_default_forward")
    def _flash_attn_default_forward_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del softmax_scale, causal
        # softmax_lse is [batch, nheads, seqlen_q] and fp32 regardless of q dtype.
        b, sq, hq = q.shape[0], q.shape[1], q.shape[2]
        return q.new_empty(b, sq, hq, v.shape[-1]), q.new_empty(b, hq, sq, dtype=torch.float32)

    def _flash_attn_default_setup_context(ctx, inputs, output):
        q, k, v, softmax_scale, causal = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)
        # Nobody should differentiate through `lse`: make autograd error loudly if a caller wires it into
        # a loss, rather than silently produce zero/None grads (the backward drops grad_lse).
        ctx.mark_non_differentiable(lse)
        # FA2's forward resolves softmax_scale=None to 1/sqrt(head_dim) itself, but `_flash_attn_backward`
        # rejects None at the C++ binding, so save a real float.
        ctx.softmax_scale = q.shape[-1]**-0.5 if softmax_scale is None else softmax_scale
        ctx.causal = causal

    def _flash_attn_default_backward(ctx, grad_out, grad_lse):
        del grad_lse
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        # Writes into dq/dk/dv in place. flash-attn==2.8.1 (the version FastVideo pins) requires all of these
        # kwargs explicitly; they match the forward's defaults, and rng_state=None is correct for dropout_p=0.
        _fa2_backward(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            dq,
            dk,
            dv,
            dropout_p=0.0,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
            rng_state=None,
        )
        return dq, dk, dv, None, None

    torch.library.register_autograd(
        "fastvideo::_flash_attn_default_forward",
        _flash_attn_default_backward,
        setup_context=_flash_attn_default_setup_context,
    )

    def flash_attn_func_compilable(q, k, v, softmax_scale=None, causal=False):
        out, _ = torch.ops.fastvideo._flash_attn_default_forward(q, k, v, softmax_scale, causal)
        return out
elif fa_version == "3":
    _fa_default = flash_attn_func

    @torch.library.custom_op(
        "fastvideo::_flash_attn_default_forward",
        mutates_args=(),
        device_types="cuda",
    )
    def _flash_attn_default_forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
    ) -> torch.Tensor:
        return _fa_default(q, k, v, softmax_scale=softmax_scale, causal=causal)

    @torch.library.register_fake("fastvideo::_flash_attn_default_forward")
    def _flash_attn_default_forward_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
    ) -> torch.Tensor:
        del softmax_scale, causal
        return q.new_empty(q.shape[0], q.shape[1], q.shape[2], v.shape[-1])

    def flash_attn_func_compilable(q, k, v, softmax_scale=None, causal=False):
        # The FA3 op has no registered backward, so it is opaque to autograd: route training calls to the
        # original autograd.Function (correct backward, at the cost of a dynamo graph break).
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return _fa_default(q, k, v, softmax_scale=softmax_scale, causal=causal)
        return torch.ops.fastvideo._flash_attn_default_forward(q, k, v, softmax_scale, causal)
elif fa_version == "4":
    # `flash_attn_func` is already a torch.library custom op here, so a passthrough is enough.
    def flash_attn_func_compilable(q, k, v, softmax_scale=None, causal=False):
        return flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal)
else:
    raise RuntimeError(f"Unsupported FlashAttention version: {fa_version!r} — expected "
                       f"'2', '3', or '4' from the import probe above.")
