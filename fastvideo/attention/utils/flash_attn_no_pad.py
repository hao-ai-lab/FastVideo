# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results there from are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

from typing import Any

import torch
from einops import rearrange
from flash_attn import flash_attn_varlen_qkvpacked_func
from flash_attn.bert_padding import pad_input, unpad_input

from fastvideo import envs


def _resolve_flash_attn_varlen_func() -> tuple[Any, str]:
    if envs.FASTVIDEO_FA4.get():
        # FA4 cute is explicit opt-in (see fastvideo/attention/backends/
        # flash_attn.py); with FASTVIDEO_FA4=1 an unimportable FA4 build must
        # fail loudly here rather than fall through to FA3/FA2. RuntimeError,
        # not ImportError: importers like bsa_attn.py treat ImportError as
        # "flash-attn not installed" and silently degrade to reference kernels.
        try:
            from fastvideo.attention.utils.flash_attn_cute import (
                flash_attn_varlen_func as flash_attn_varlen_func_cute, )
        except ImportError as e:
            raise RuntimeError(f"FASTVIDEO_FA4=1 but flash_attn.cute (FA4) is not usable ({e}); "
                               "fix the FA4 install (see the flash-attn-4 pin in pyproject.toml) "
                               "or unset FASTVIDEO_FA4.") from e

        return flash_attn_varlen_func_cute, "4"
    try:
        from flash_attn_interface import (
            flash_attn_varlen_func as flash_attn_varlen_func_interface, )

        return flash_attn_varlen_func_interface, "3"
    except ImportError:
        from flash_attn import (
            flash_attn_varlen_func as flash_attn_varlen_func_flash, )

        return flash_attn_varlen_func_flash, "2"


flash_attn_varlen_func_impl, _FA_VARLEN_VERSION = _resolve_flash_attn_varlen_func()

# FA2-only: the private varlen backward we register against the custom ops
# below. FA3 / FA4 have different private signatures and validation paths
# (Hopper / Blackwell boxes) — those legs keep the autograd carve-out
# pattern from PR #1373 until their setup PRs land.
if _FA_VARLEN_VERSION == "2":
    from flash_attn.flash_attn_interface import (
        _flash_attn_varlen_backward as _fa2_varlen_backward, )


def _unpad_q_k_v(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, query_mask: torch.Tensor, key_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """[b, s, h, d] -> [nnz, h, d] each, plus q_indices, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k."""
    q, q_indices, cu_seqlens_q, max_seqlen_q, _ = unpad_input(rearrange(query, "b s h d -> b s (h d)"), query_mask)
    k, _, cu_seqlens_k, max_seqlen_k, _ = unpad_input(rearrange(key, "b s h d -> b s (h d)"), key_mask)
    v = unpad_input(rearrange(value, "b s h d -> b s (h d)"), key_mask)[0]
    # All three are folded with the query's head count.
    q, k, v = (rearrange(t, "nnz (h d) -> nnz h d", h=query.shape[2]) for t in (q, k, v))
    return q, k, v, q_indices, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k


def _unpad_qkv(qkv: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """[b, s, 3, h, d] -> [nnz, 3, h, d], plus the indices, cu_seqlens and max_seqlen of ``mask``."""
    x = rearrange(qkv, "b s three h d -> b s (three h d)")
    x_unpad, indices, cu_seqlens, max_seqlen, _ = unpad_input(x, mask)
    x_unpad = rearrange(x_unpad, "nnz (three h d) -> nnz three h d", three=3, h=qkv.shape[-2])
    return x_unpad, indices, cu_seqlens, max_seqlen


def _repad(x_unpad: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    """[nnz, h, d] -> [batch, seqlen, h, d]."""
    padded = pad_input(rearrange(x_unpad, "nnz h d -> nnz (h d)"), indices, batch, seqlen)
    return rearrange(padded, "b s (h d) -> b s h d", h=x_unpad.shape[1])


def flash_attn_no_pad(qkv: torch.Tensor,
                      key_padding_mask: torch.Tensor,
                      causal: bool = False,
                      dropout_p: float = 0.0,
                      softmax_scale: float | None = None,
                      deterministic: bool = False) -> torch.Tensor:
    batch_size, seqlen = qkv.shape[0], qkv.shape[1]
    x_unpad, indices, cu_seqlens, max_s = _unpad_qkv(qkv, key_padding_mask)
    output_unpad = flash_attn_varlen_qkvpacked_func(x_unpad,
                                                    cu_seqlens,
                                                    max_s,
                                                    dropout_p,
                                                    softmax_scale=softmax_scale,
                                                    causal=causal,
                                                    deterministic=deterministic)
    return _repad(output_unpad, indices, batch_size, seqlen)


def flash_attn_no_pad_v3(qkv: torch.Tensor,
                         key_padding_mask: torch.Tensor,
                         causal: bool = False,
                         dropout_p: float = 0.0,
                         softmax_scale: float | None = None,
                         deterministic: bool = False) -> torch.Tensor:
    from flash_attn_interface import flash_attn_varlen_func as flash_attn_varlen_func_v3

    if flash_attn_varlen_func_v3 is None:
        raise ImportError("FlashAttention V3 backend not available")

    batch_size, seqlen, _, _, _ = qkv.shape
    query, key, value = qkv.unbind(dim=2)
    (query_unpad, key_unpad, value_unpad, indices, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
     _) = _unpad_q_k_v(query, key, value, key_padding_mask, key_padding_mask)
    output_unpad = flash_attn_varlen_func_v3(query_unpad,
                                             key_unpad,
                                             value_unpad,
                                             cu_seqlens_q,
                                             cu_seqlens_k,
                                             max_seqlen_q,
                                             max_seqlen_q,
                                             softmax_scale=softmax_scale,
                                             causal=causal,
                                             deterministic=deterministic)
    return _repad(output_unpad, indices, batch_size, seqlen)


def flash_attn_varlen_qk_no_pad(query: torch.Tensor,
                                key: torch.Tensor,
                                value: torch.Tensor,
                                query_padding_mask: torch.Tensor,
                                key_padding_mask: torch.Tensor,
                                causal: bool = False,
                                dropout_p: float = 0.0,
                                softmax_scale: float | None = None,
                                deterministic: bool = False) -> torch.Tensor:
    batch_size, q_seqlen, _, _ = query.shape
    (query_unpad, key_unpad, value_unpad, q_indices, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
     max_seqlen_k) = _unpad_q_k_v(query, key, value, query_padding_mask, key_padding_mask)
    output_unpad = flash_attn_varlen_func_impl(query_unpad,
                                               key_unpad,
                                               value_unpad,
                                               cu_seqlens_q,
                                               cu_seqlens_k,
                                               max_seqlen_q,
                                               max_seqlen_k,
                                               dropout_p=dropout_p,
                                               softmax_scale=softmax_scale,
                                               causal=causal,
                                               deterministic=deterministic)
    return _repad(output_unpad, q_indices, batch_size, q_seqlen)


# torch.compile traceability + register_autograd parity for the masked /
# varlen attention paths.
#
# Wraps the two entry points `FlashAttentionImpl.forward` calls
# (`flash_attn_no_pad`, `flash_attn_varlen_qk_no_pad`) as
# `torch.library.custom_op`s so dynamo sees one traceable node — the
# internal unpad / pad bookkeeping (data-dependent `nnz` shapes) runs
# eager inside the op, and the op's outputs are the statically-shaped
# padded tensors. This mirrors the FA2 default-path wrapper in
# `fastvideo/attention/backends/flash_attn.py`.
#
# Autograd: on FA2 we register a real backward (`register_autograd`)
# that calls FA2's `_flash_attn_varlen_backward` on the unpadded form
# — re-unpadding the saved padded tensors using the saved mask. The
# `softmax_lse` from the varlen forward is naturally unpadded
# (`[nheads, total_q]`); we pad it to `[batch, nheads, seqlen]` on
# the way out (statically shaped) and re-unpad in backward. So
# training backprops *through* the op (no graph break on the training
# path either).
#
# FA3 / FA4 keep the autograd carve-out pattern from PR #1373: the
# custom op has forward + fake only, and `*_compilable` falls back to
# the original autograd.Function for grad-enabled calls. Those legs
# are gated on Hopper-class / Blackwell-class boxes for backward
# validation and ship as separate follow-ups.

if _FA_VARLEN_VERSION == "2":

    def _repad_lse(lse_unpad: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
        """FA2 varlen returns [h, nnz]: transpose to [nnz, h], pad to [b, s, h], permute to [b, h, s] -- statically
        shaped so register_fake matches."""
        return pad_input(lse_unpad.t().contiguous(), indices, batch, seqlen).permute(0, 2, 1).contiguous()

    def _index_unpad(x: torch.Tensor, indices: torch.Tensor, h: int, d: int) -> torch.Tensor:
        """Unpad [b, s, h, d] with already computed ``indices``. Another `unpad_input` call would re-run `nonzero` +
        `cumsum` + a `.max().item()` GPU→CPU sync."""
        return x.flatten(0, 1)[indices].view(-1, h, d).contiguous()

    def _varlen_grads(ctx, grad_out: torch.Tensor, out_padded: torch.Tensor, lse_padded: torch.Tensor, q: torch.Tensor,
                      k: torch.Tensor, v: torch.Tensor, q_indices: torch.Tensor, cu_seqlens_q: torch.Tensor,
                      cu_seqlens_k: torch.Tensor, max_seqlen_q: int, max_seqlen_k: int) -> list[torch.Tensor]:
        """FA2 varlen backward on unpadded q/k/v; out / dout / lse follow q's shape, so index with q_indices."""
        h, d = q.shape[1:]
        # lse_padded [b, h, s] -> [b, s, h] -> [nnz, h] -> [h, nnz].
        lse_unpad = lse_padded.permute(0, 2, 1).contiguous().flatten(0, 1)[q_indices].t().contiguous()
        grads = [torch.empty_like(t) for t in (q, k, v)]
        _fa2_varlen_backward(_index_unpad(grad_out, q_indices, h, d),
                             q,
                             k,
                             v,
                             _index_unpad(out_padded, q_indices, h, d),
                             lse_unpad,
                             *grads,
                             cu_seqlens_q=cu_seqlens_q,
                             cu_seqlens_k=cu_seqlens_k,
                             max_seqlen_q=max_seqlen_q,
                             max_seqlen_k=max_seqlen_k,
                             dropout_p=ctx.dropout_p,
                             softmax_scale=ctx.softmax_scale,
                             causal=ctx.causal,
                             window_size_left=-1,
                             window_size_right=-1,
                             softcap=0.0,
                             alibi_slopes=None,
                             deterministic=ctx.deterministic,
                             rng_state=None)
        return grads

    # ---------- masked self-attention: flash_attn_no_pad (FA2) ----------

    @torch.library.custom_op("fastvideo::_flash_attn_no_pad_forward", mutates_args=(), device_types="cuda")
    def _flash_attn_no_pad_forward(qkv: torch.Tensor, key_padding_mask: torch.Tensor, causal: bool, dropout_p: float,
                                   softmax_scale: float | None,
                                   deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, _three, _h, _d = qkv.shape
        x_unpad, indices, cu_seqlens, max_s = _unpad_qkv(qkv, key_padding_mask)
        out_unpad, lse_unpad, _ = flash_attn_varlen_qkvpacked_func(x_unpad,
                                                                   cu_seqlens,
                                                                   max_s,
                                                                   dropout_p,
                                                                   softmax_scale=softmax_scale,
                                                                   causal=causal,
                                                                   deterministic=deterministic,
                                                                   return_attn_probs=True)
        return _repad(out_unpad, indices, b, s), _repad_lse(lse_unpad, indices, b, s)

    @torch.library.register_fake("fastvideo::_flash_attn_no_pad_forward")
    def _flash_attn_no_pad_forward_fake(qkv: torch.Tensor, key_padding_mask: torch.Tensor, causal: bool,
                                        dropout_p: float, softmax_scale: float | None,
                                        deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, _three, h, d = qkv.shape
        return qkv.new_empty(b, s, h, d), qkv.new_empty(b, h, s, dtype=torch.float32)

    def _flash_attn_no_pad_setup_context(ctx, inputs, output):
        qkv, key_padding_mask, ctx.causal, ctx.dropout_p, softmax_scale, ctx.deterministic = inputs
        out, lse = output
        ctx.save_for_backward(qkv, out, lse, key_padding_mask)
        # Auxiliary output, not differentiable — see default-path note.
        ctx.mark_non_differentiable(lse)
        # FA2's varlen backward requires a concrete float for softmax_scale.
        ctx.softmax_scale = qkv.shape[-1]**-0.5 if softmax_scale is None else softmax_scale

    def _flash_attn_no_pad_backward(ctx, grad_out, grad_lse):
        # lse is saved-for-backward, not differentiated.
        qkv, out_padded, lse_padded, key_padding_mask = ctx.saved_tensors
        b, s = qkv.shape[:2]
        x_unpad, indices, cu_seqlens, max_s = _unpad_qkv(qkv, key_padding_mask)
        q_unpad, k_unpad, v_unpad = (t.contiguous() for t in x_unpad.unbind(dim=1))
        grads = _varlen_grads(ctx, grad_out, out_padded, lse_padded, q_unpad, k_unpad, v_unpad, indices, cu_seqlens,
                              cu_seqlens, max_s, max_s)
        # 6 inputs total: qkv, key_padding_mask, causal, dropout_p, softmax_scale, deterministic.
        return torch.stack([_repad(grad, indices, b, s) for grad in grads], dim=2), None, None, None, None, None

    torch.library.register_autograd("fastvideo::_flash_attn_no_pad_forward",
                                    _flash_attn_no_pad_backward,
                                    setup_context=_flash_attn_no_pad_setup_context)

    # ---------- cross-attention: flash_attn_varlen_qk_no_pad (FA2) ----------

    @torch.library.custom_op("fastvideo::_flash_attn_varlen_qk_no_pad_forward", mutates_args=(), device_types="cuda")
    def _flash_attn_varlen_qk_no_pad_forward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                             query_padding_mask: torch.Tensor, key_padding_mask: torch.Tensor,
                                             causal: bool, dropout_p: float, softmax_scale: float | None,
                                             deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
        b, sq, _, _ = query.shape
        (q_unpad, k_unpad, v_unpad, q_indices, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
         max_seqlen_k) = _unpad_q_k_v(query, key, value, query_padding_mask, key_padding_mask)
        out_unpad, lse_unpad, _ = flash_attn_varlen_func_impl(q_unpad,
                                                              k_unpad,
                                                              v_unpad,
                                                              cu_seqlens_q,
                                                              cu_seqlens_k,
                                                              max_seqlen_q,
                                                              max_seqlen_k,
                                                              dropout_p=dropout_p,
                                                              softmax_scale=softmax_scale,
                                                              causal=causal,
                                                              deterministic=deterministic,
                                                              return_attn_probs=True)
        return _repad(out_unpad, q_indices, b, sq), _repad_lse(lse_unpad, q_indices, b, sq)

    @torch.library.register_fake("fastvideo::_flash_attn_varlen_qk_no_pad_forward")
    def _flash_attn_varlen_qk_no_pad_forward_fake(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                                  query_padding_mask: torch.Tensor, key_padding_mask: torch.Tensor,
                                                  causal: bool, dropout_p: float, softmax_scale: float | None,
                                                  deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
        b, sq, h, _ = query.shape
        # `out`'s head_dim comes from value (d_v), matching the real forward's
        # out_padded ([b, sq, h, d_v]); it can differ from query's d_q.
        return query.new_empty(b, sq, h, value.shape[-1]), query.new_empty(b, h, sq, dtype=torch.float32)

    def _flash_attn_varlen_qk_no_pad_setup_context(ctx, inputs, output):
        query, key, value, q_mask, k_mask, ctx.causal, ctx.dropout_p, softmax_scale, ctx.deterministic = inputs
        out, lse = output
        ctx.save_for_backward(query, key, value, out, lse, q_mask, k_mask)
        # Auxiliary output, not differentiable — see default-path note.
        ctx.mark_non_differentiable(lse)
        ctx.softmax_scale = query.shape[-1]**-0.5 if softmax_scale is None else softmax_scale

    def _flash_attn_varlen_qk_no_pad_backward(ctx, grad_out, grad_lse):
        query, key, value, out_padded, lse_padded, query_padding_mask, key_padding_mask = ctx.saved_tensors
        b, sq, h, d = query.shape
        sk = key.shape[1]
        q_unpad, q_indices, cu_seqlens_q, max_seqlen_q, _ = unpad_input(rearrange(query, "b s h d -> b s (h d)"),
                                                                        query_padding_mask)
        k_unpad, k_indices, cu_seqlens_k, max_seqlen_k, _ = unpad_input(rearrange(key, "b s h d -> b s (h d)"),
                                                                        key_padding_mask)
        q_unpad, k_unpad = (rearrange(t, "nnz (h d) -> nnz h d", h=h).contiguous() for t in (q_unpad, k_unpad))
        dq, dk, dv = _varlen_grads(ctx, grad_out, out_padded, lse_padded, q_unpad, k_unpad,
                                   _index_unpad(value, k_indices, h, d), q_indices, cu_seqlens_q, cu_seqlens_k,
                                   max_seqlen_q, max_seqlen_k)
        dq, dk, dv = _repad(dq, q_indices, b, sq), _repad(dk, k_indices, b, sk), _repad(dv, k_indices, b, sk)
        # 9 inputs total: query, key, value, q_mask, k_mask, causal, dropout_p, softmax_scale, deterministic.
        return dq, dk, dv, None, None, None, None, None, None

    torch.library.register_autograd("fastvideo::_flash_attn_varlen_qk_no_pad_forward",
                                    _flash_attn_varlen_qk_no_pad_backward,
                                    setup_context=_flash_attn_varlen_qk_no_pad_setup_context)

    # ---------- public dispatchers (FA2: autograd flows through the op) -----


    def flash_attn_no_pad_compilable(qkv,
                                     key_padding_mask,
                                     causal=False,
                                     dropout_p=0.0,
                                     softmax_scale=None,
                                     deterministic=False):
        """dynamo-traceable wrapper around ``flash_attn_no_pad`` (registered op,
        full register_autograd on FA2 — both inference and training go through
        the op, no graph break on either)."""
        return torch.ops.fastvideo._flash_attn_no_pad_forward(qkv, key_padding_mask, causal, dropout_p, softmax_scale,
                                                              deterministic)[0]

    def flash_attn_varlen_qk_no_pad_compilable(query,
                                               key,
                                               value,
                                               query_padding_mask,
                                               key_padding_mask,
                                               causal=False,
                                               dropout_p=0.0,
                                               softmax_scale=None,
                                               deterministic=False):
        """dynamo-traceable wrapper around ``flash_attn_varlen_qk_no_pad`` (registered
        op, full register_autograd on FA2)."""
        return torch.ops.fastvideo._flash_attn_varlen_qk_no_pad_forward(query, key, value, query_padding_mask,
                                                                        key_padding_mask, causal, dropout_p,
                                                                        softmax_scale, deterministic)[0]

else:
    # ---------- FA3 / FA4: carve-out (forward+fake only, no real backward) ---
    # Same pattern as the parked varlen-extension and the FA3 default leg in
    # `fastvideo/attention/backends/flash_attn.py`. Real backward for these
    # versions is a follow-up gated on Hopper / Blackwell box validation.

    @torch.library.custom_op("fastvideo::_flash_attn_no_pad_forward", mutates_args=(), device_types="cuda")
    def _flash_attn_no_pad_forward(qkv: torch.Tensor, key_padding_mask: torch.Tensor, causal: bool, dropout_p: float,
                                   softmax_scale: float | None, deterministic: bool) -> torch.Tensor:
        return flash_attn_no_pad(qkv, key_padding_mask, causal, dropout_p, softmax_scale, deterministic)

    @torch.library.register_fake("fastvideo::_flash_attn_no_pad_forward")
    def _flash_attn_no_pad_forward_fake(qkv: torch.Tensor, key_padding_mask: torch.Tensor, causal: bool,
                                        dropout_p: float, softmax_scale: float | None,
                                        deterministic: bool) -> torch.Tensor:
        b, s, _three, h, d = qkv.shape
        return qkv.new_empty(b, s, h, d)

    @torch.library.custom_op("fastvideo::_flash_attn_varlen_qk_no_pad_forward", mutates_args=(), device_types="cuda")
    def _flash_attn_varlen_qk_no_pad_forward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                             query_padding_mask: torch.Tensor, key_padding_mask: torch.Tensor,
                                             causal: bool, dropout_p: float, softmax_scale: float | None,
                                             deterministic: bool) -> torch.Tensor:
        return flash_attn_varlen_qk_no_pad(query, key, value, query_padding_mask, key_padding_mask, causal, dropout_p,
                                           softmax_scale, deterministic)

    @torch.library.register_fake("fastvideo::_flash_attn_varlen_qk_no_pad_forward")
    def _flash_attn_varlen_qk_no_pad_forward_fake(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                                  query_padding_mask: torch.Tensor, key_padding_mask: torch.Tensor,
                                                  causal: bool, dropout_p: float, softmax_scale: float | None,
                                                  deterministic: bool) -> torch.Tensor:
        b, sq, h, _ = query.shape
        # `out`'s head_dim comes from value (d_v), matching the real forward's
        # output ([b, sq, h, d_v]); it can differ from query's d_q.
        return query.new_empty(b, sq, h, value.shape[-1])

    def flash_attn_no_pad_compilable(qkv,
                                     key_padding_mask,
                                     causal=False,
                                     dropout_p=0.0,
                                     softmax_scale=None,
                                     deterministic=False):
        if torch.is_grad_enabled() and qkv.requires_grad:
            return flash_attn_no_pad(qkv, key_padding_mask, causal, dropout_p, softmax_scale, deterministic)
        return torch.ops.fastvideo._flash_attn_no_pad_forward(qkv, key_padding_mask, causal, dropout_p, softmax_scale,
                                                              deterministic)

    def flash_attn_varlen_qk_no_pad_compilable(query,
                                               key,
                                               value,
                                               query_padding_mask,
                                               key_padding_mask,
                                               causal=False,
                                               dropout_p=0.0,
                                               softmax_scale=None,
                                               deterministic=False):
        if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
            return flash_attn_varlen_qk_no_pad(query, key, value, query_padding_mask, key_padding_mask, causal,
                                               dropout_p, softmax_scale, deterministic)
        return torch.ops.fastvideo._flash_attn_varlen_qk_no_pad_forward(query, key, value, query_padding_mask,
                                                                        key_padding_mask, causal, dropout_p,
                                                                        softmax_scale, deterministic)
