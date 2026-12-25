# SPDX-License-Identifier: Apache-2.0
import importlib.util

import torch

from fastvideo import envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

if envs.FASTVIDEO_FA4.get():
    try:
        from fastvideo.attention.utils.flash_attn_cute import flash_attn_func
    except ImportError as err:
        raise RuntimeError(
            f"FASTVIDEO_FA4=1 but flash_attn.cute (FA4) is not usable ({err}); "
            "fix the FA4 install (see the flash-attn-4 pin in pyproject.toml) "
            "or unset FASTVIDEO_FA4."
        ) from err
    fa_version = "4"
else:
    try:
        from flash_attn_interface import flash_attn_func as _fa3_func

        flash_attn_func = _fa3_func
        fa_version = "3"
    except ImportError:
        from flash_attn import flash_attn_func as _fa2_func

        flash_attn_func = _fa2_func
        fa_version = "2"
    try:
        if importlib.util.find_spec("flash_attn.cute") is not None:
            logger.info(
                "flash_attn.cute (FA4) is installed but not enabled; "
                "set FASTVIDEO_FA4=1 to use it for inference."
            )
    except ImportError:
        pass


if fa_version == "2":
    from flash_attn.flash_attn_interface import _flash_attn_backward as _fa2_bwd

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
        out, lse, _ = _fa_default(q, k, v, softmax_scale=softmax_scale, causal=causal, return_attn_probs=True)
        return out, lse

    @torch.library.register_fake("fastvideo::_flash_attn_default_forward")
    def _flash_attn_default_forward_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float | None,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (k, softmax_scale, causal)
        b, sq, hq = q.shape[:3]
        return q.new_empty(b, sq, hq, v.shape[-1]), q.new_empty(b, hq, sq, dtype=torch.float32)

    def _setup_fa2_ctx(ctx, inputs, output):
        q, k, v, softmax_scale, causal = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.mark_non_differentiable(lse)
        ctx.softmax_scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        ctx.causal = causal

    def _run_fa2_bwd(ctx, grad_out, grad_lse):
        _ = grad_lse
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _fa2_bwd(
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
        _run_fa2_bwd,
        setup_context=_setup_fa2_ctx,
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
        _ = (k, softmax_scale, causal)
        return q.new_empty(q.shape[0], q.shape[1], q.shape[2], v.shape[-1])

    def flash_attn_func_compilable(q, k, v, softmax_scale=None, causal=False):
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            return _fa_default(q, k, v, softmax_scale=softmax_scale, causal=causal)
        return torch.ops.fastvideo._flash_attn_default_forward(q, k, v, softmax_scale, causal)

elif fa_version == "4":

    def flash_attn_func_compilable(q, k, v, softmax_scale=None, causal=False):
        return flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal)

else:
    raise RuntimeError(
        f"Unsupported FlashAttention version: {fa_version!r} — expected "
        "'2', '3', or '4' from the import probe above."
    )
