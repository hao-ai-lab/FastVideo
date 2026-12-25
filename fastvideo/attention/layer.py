# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache, wraps
from typing import Any

import torch
import torch.nn as nn

import fastvideo.envs as envs
from fastvideo.attention.backends.abstract import AttentionMetadata
from fastvideo.attention.selector import backend_name_to_enum, get_attn_backend
from fastvideo.distributed.communication_op import (sequence_model_parallel_all_gather,
                                                    sequence_model_parallel_all_to_all_4D)
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.forward_context import get_forward_context
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.utils import get_compute_dtype
from fastvideo.layers.rotary_embedding import _apply_rotary_emb


@lru_cache(maxsize=32)
def _joint_sequence_index(main_local: int, secondary_local: int, main_len: int, secondary_len: int,
                          device: torch.device) -> torch.Tensor:
    """Rows of ``[main[:main_len]; secondary[:secondary_len]]`` in the head-scattering all-to-all of per-rank shards.

    Every rank sends its ``[main; secondary]`` shard of ``main_local + secondary_local`` rows, and the all-to-all
    concatenates the shards in rank order, so main row ``i`` arrives at ``(i // main_local) * chunk + i % main_local``
    and secondary row ``j`` at ``(j // secondary_local) * chunk + main_local + j % secondary_local``. The rows past
    ``main_len`` and ``secondary_len`` are sequence-parallel padding and are left out.
    """
    chunk = main_local + secondary_local
    main = torch.arange(main_len, device=device)
    secondary = torch.arange(secondary_len, device=device)
    return torch.cat([(main // main_local) * chunk + main % main_local,
                      (secondary // secondary_local) * chunk + main_local + secondary % secondary_local])


def _apply_rope_to_qk(x: torch.Tensor, batch_size: int, seq_len: int,
                      freqs_cis: tuple[torch.Tensor, torch.Tensor] | None) -> None:
    """In-place RoPE on the first ``seq_len`` rows of Q and K, the leading two batches of a QKV stack."""
    if freqs_cis is not None:
        cos, sin = freqs_cis
        x[:batch_size * 2, :seq_len] = _apply_rotary_emb(x[:batch_size * 2, :seq_len], cos, sin, is_neox_style=False)


def _scatter_sequence(x: torch.Tensor, padded_len: int, pad_seq_len: int,
                      joint_index: torch.Tensor | None) -> torch.Tensor:
    """Restore the sequence-parallel padding (as zeros, so those rows stay finite downstream) and all-to-all the rows
    back to every rank's shard. ``joint_index`` holds the rows of a joint ``[main; secondary]`` sequence."""
    if joint_index is None:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad_seq_len))
    else:
        x = torch.index_copy(x.new_zeros(x.shape[0], padded_len, *x.shape[2:]), 1, joint_index, x)
    return sequence_model_parallel_all_to_all_4D(x, scatter_dim=1, gather_dim=2)


def _local_heads(num_heads: int) -> slice:
    """The heads this rank holds after the all-to-all, which replicated rows are cut down to."""
    local_rank = get_sp_parallel_rank()
    heads_per_rank = num_heads // get_sp_world_size()
    return slice(local_rank * heads_per_rank, (local_rank + 1) * heads_per_rank)


def _attention_compile_disabled() -> bool:
    """Whether to keep attention ``forward`` out of the torch.compile graph (the default)."""
    return envs.FASTVIDEO_DISABLE_ATTENTION_COMPILE.get()


def _attention_compile_explicitly_disabled() -> bool:
    """Whether the environment explicitly requests the eager boundary.

    Regional compile can override the historical default for one loaded
    transformer, but it must still honor an explicit debugging escape hatch.
    """
    return envs.FASTVIDEO_DISABLE_ATTENTION_COMPILE.is_set() and _attention_compile_disabled()


def _maybe_compiler_disable(fn):
    """Defer the eager/traceable choice to each attention instance.

    Ordinary instances stay on the historical eager boundary while the
    regional loader can opt in only the attention modules owned by the
    transformer it is compiling.
    """
    disabled_fn = torch.compiler.disable(fn)

    @wraps(fn)
    def _dispatch(self, *args, **kwargs):
        if self._compile_forward_enabled:
            return fn(self, *args, **kwargs)
        return disabled_fn(self, *args, **kwargs)

    return _dispatch


class _BackendAttention(nn.Module):
    """Backend resolution and state shared by the attention layers."""

    def _init_backend(self, num_heads: int, head_size: int, num_kv_heads: int | None, softmax_scale: float | None,
                      selector_args: dict[str, Any], impl_args: dict[str, Any]) -> None:
        self.softmax_scale = head_size**-0.5 if softmax_scale is None else softmax_scale
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.dtype = get_compute_dtype()
        attn_backend = get_attn_backend(head_size, self.dtype, **selector_args)
        self.backend = backend_name_to_enum(attn_backend.get_name())
        # An impl with learnable parameters (e.g. SLA's proj_l) is an nn.Module, so this registers it as a submodule.
        self.attn_impl = attn_backend.get_impl_cls()(num_heads=num_heads,
                                                     head_size=head_size,
                                                     softmax_scale=self.softmax_scale,
                                                     num_kv_heads=self.num_kv_heads,
                                                     **impl_args)


class DistributedAttention(_BackendAttention):
    """Distributed attention layer.
    """

    def __init__(self,
                 num_heads: int,
                 head_size: int,
                 num_kv_heads: int | None = None,
                 softmax_scale: float | None = None,
                 causal: bool = False,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...]
                 | None = None,
                 prefix: str = "",
                 **extra_impl_args) -> None:
        super().__init__()
        self._init_backend(num_heads, head_size, num_kv_heads, softmax_scale,
                           dict(supported_attention_backends=supported_attention_backends),
                           dict(causal=causal, prefix=f"{prefix}.impl", **extra_impl_args))
        # Preserve the historical compiler-disabled default. The regional
        # inference loader may enable this one instance after validating the
        # transformer's resolved backend; no process-global default changes.
        self._compile_forward_enabled = not _attention_compile_disabled()

    def _set_compile_forward_enabled(self, enabled: bool) -> None:
        self._compile_forward_enabled = enabled

    @_maybe_compiler_disable
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int | None = None,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_metadata: AttentionMetadata | None = None,
        secondary_q: torch.Tensor | None = None,
        secondary_k: torch.Tensor | None = None,
        secondary_v: torch.Tensor | None = None,
        secondary_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Attention over sequence-parallel shards of ``[batch_size, seq_len, num_heads, head_dim]`` Q, K and V.

        Args:
            original_seq_len: Original (unpadded) full sequence length.
            replicated_q, replicated_k, replicated_v: Rows every rank holds in full, typically text tokens.
            secondary_q, secondary_k, secondary_v: Shards of a second sequence that is sharded across the
                sequence-parallel ranks like the main one (padded to the same multiple), typically text tokens. It
                rides the same all-to-all and joins after the main rows as ``[main; secondary]``; RoPE applies to
                the main rows only. Exclusive with the replicated tensors.
            secondary_seq_len: Original (unpadded) full length of the secondary sequence.

        Returns:
            The output of the main sequence, and that of the replicated tokens or this rank's shard of the secondary
            output, if either is provided.
        """
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"
        secondary_local = 0
        if secondary_q is not None:
            assert secondary_k is not None and secondary_v is not None and secondary_seq_len is not None, (
                "Secondary Q, K, V and its sequence length go together")
            secondary_local = secondary_q.shape[1]
            q = torch.cat([q, secondary_q], dim=1)
            k = torch.cat([k, secondary_k], dim=1)
            v = torch.cat([v, secondary_v], dim=1)
        return self.forward_stacked(
            torch.cat([q, k, v], dim=0),
            original_seq_len=original_seq_len,
            replicated_q=replicated_q,
            replicated_k=replicated_k,
            replicated_v=replicated_v,
            freqs_cis=freqs_cis,
            attn_metadata=attn_metadata,
            secondary_local=secondary_local,
            secondary_seq_len=secondary_seq_len,
        )

    def forward_stacked(
        self,
        qkv: torch.Tensor,
        original_seq_len: int | None = None,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_metadata: AttentionMetadata | None = None,
        secondary_local: int = 0,
        secondary_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Attention over a pre-stacked ``[3*batch, seq_len, num_heads, head_dim]`` QKV buffer.

        Identical to :meth:`forward` after its ``torch.cat``, so a fused QKV
        prologue that already wrote the stack (e.g. MiniMax H3's MotionKernel
        prologue) can skip that copy. ``secondary_local`` trailing rows of each
        shard are a secondary sequence (see :meth:`forward`) of full length
        ``secondary_seq_len``.
        """
        stacked, shard_len, num_heads, _ = qkv.shape
        local_heads = _local_heads(num_heads)
        if secondary_local > 0:
            assert secondary_seq_len is not None, "A secondary sequence needs its original length"
            assert replicated_q is None, "A secondary sequence and replicated tokens are exclusive"
            assert original_seq_len is not None, "A secondary sequence needs the main sequence's original length"
        main_local = shard_len - secondary_local
        forward_context = get_forward_context()
        ctx_attn_metadata = attn_metadata if attn_metadata is not None else forward_context.attn_metadata

        # Redistribute heads across the sequence dimension: each rank gets the
        # full sequence for its share of the heads. The sequence-parallel
        # padding is left out for attention and restored before returning.
        qkv = sequence_model_parallel_all_to_all_4D(qkv, scatter_dim=2, gather_dim=1)
        padded_len = qkv.shape[1]
        joint_index = None
        if secondary_local > 0:
            assert original_seq_len is not None
            joint_index = _joint_sequence_index(main_local, secondary_local, original_seq_len, secondary_seq_len,
                                                qkv.device)
            qkv = qkv.index_select(1, joint_index)
        else:
            original_seq_len = original_seq_len or padded_len
            qkv = qkv[:, :original_seq_len]
        pad_seq_len = padded_len - original_seq_len
        _apply_rope_to_qk(qkv, stacked // 3, original_seq_len, freqs_cis)
        qkv = self.attn_impl.preprocess_qkv(qkv, ctx_attn_metadata)
        if replicated_q is not None:
            assert replicated_k is not None and replicated_v is not None
            replicated_qkv = torch.cat([replicated_q, replicated_k, replicated_v], dim=0)
            qkv = torch.cat([qkv, replicated_qkv[:, :, local_heads]], dim=1)

        q, k, v = qkv.chunk(3, dim=0)
        output = self.attn_impl.forward(q, k, v, ctx_attn_metadata)

        replicated_output = None
        if replicated_q is not None:
            # TODO: make this asynchronous
            replicated_output = sequence_model_parallel_all_gather(output[:, original_seq_len:].contiguous(), dim=2)
            output = output[:, :original_seq_len]
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)
        output = _scatter_sequence(output, padded_len, pad_seq_len, joint_index)
        if joint_index is not None:
            return output[:, :main_local], output[:, main_local:]
        return output, replicated_output


class DistributedAttention_VSA(DistributedAttention):
    """Distributed attention layer with VSA support.
    """

    @_maybe_compiler_disable
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        original_seq_len: int,
        replicated_q: torch.Tensor | None = None,
        replicated_k: torch.Tensor | None = None,
        replicated_v: torch.Tensor | None = None,
        gate_compress: torch.Tensor | None = None,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_metadata: AttentionMetadata | None = None,
        secondary_q: torch.Tensor | None = None,
        secondary_k: torch.Tensor | None = None,
        secondary_v: torch.Tensor | None = None,
        secondary_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """:meth:`DistributedAttention.forward` with ``gate_compress``, the ``[batch_size, seq_len, num_heads,
        head_dim]`` gate of the compression branch (replicated and secondary rows have none).

        Replicated or secondary (text) tokens join the all-to-all'd video tokens as ``[video; text]`` before the
        backend tiles the packed sequence, so the metadata must describe that whole sequence. Only the H3 backend
        tiles a packed sequence; the Wan backend tiles the video tokens alone and rejects text tokens.
        """
        has_replicated = replicated_q is not None
        has_secondary = secondary_q is not None
        if has_replicated:
            assert replicated_k is not None and replicated_v is not None, "Replicated Q, K and V go together"
        if has_secondary:
            assert secondary_k is not None and secondary_v is not None and secondary_seq_len is not None, (
                "Secondary Q, K, V and its sequence length go together")
            assert not has_replicated, "A secondary sequence and replicated tokens are exclusive"
        if has_replicated or has_secondary:
            assert self.backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3, (
                "Text tokens need a VSA backend that tiles a packed sequence (VIDEO_SPARSE_ATTN_H3)")
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        forward_context = get_forward_context()
        ctx_attn_metadata = attn_metadata if attn_metadata is not None else forward_context.attn_metadata
        batch_size, seq_len, num_heads, _ = q.shape

        # A caller with a structurally-zero gate passes None and skips the
        # gate's share of the all-to-all/tile traffic.
        stack = [q, k, v] if gate_compress is None else [q, k, v, gate_compress]
        has_text = has_replicated or has_secondary
        text = [replicated_q, replicated_k, replicated_v] if has_replicated else [secondary_q, secondary_k, secondary_v]
        # VSA kernels compute BF16; FP32 norm outputs otherwise double the
        # training all-to-all and fresh tile buffers.
        if (self.backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3 and torch.is_grad_enabled() and q.requires_grad
                and q.dtype is not torch.bfloat16):
            stack = [x.to(torch.bfloat16) for x in stack]
            if has_text:
                text = [x.to(torch.bfloat16) for x in text]
        if has_text and gate_compress is not None:
            # A text row has no compression gate (its tile is dense).
            text.append(torch.zeros_like(text[-1]))
        if has_secondary:
            # The secondary rows ride the same all-to-all.
            stack = [torch.cat(rows, dim=1) for rows in zip(stack, text, strict=True)]

        qkvg = sequence_model_parallel_all_to_all_4D(torch.cat(stack, dim=0), scatter_dim=2, gather_dim=1)
        padded_len = qkvg.shape[1]
        pad_seq_len = padded_len - original_seq_len
        joint_index = None
        if has_secondary:
            joint_index = _joint_sequence_index(seq_len, stack[0].shape[1] - seq_len, original_seq_len,
                                                secondary_seq_len, qkvg.device)
            qkvg = qkvg.index_select(1, joint_index)
        else:
            qkvg = qkvg[:, :original_seq_len]
        _apply_rope_to_qk(qkvg, batch_size, original_seq_len, freqs_cis)
        if has_replicated:
            # Every rank holds the replicated rows for its head shard only.
            # They join after the video's RoPE, which does not apply to them.
            qkvg = torch.cat([qkvg, torch.cat(text, dim=0)[:, :, _local_heads(num_heads)]], dim=1)

        qkvg = self.attn_impl.preprocess_qkv(qkvg, ctx_attn_metadata)
        if gate_compress is None:
            q, k, v = qkvg.chunk(3, dim=0)
        else:
            q, k, v, gate_compress = qkvg.chunk(4, dim=0)
        output = self.attn_impl.forward(q, k, v, gate_compress, ctx_attn_metadata)  # type: ignore[call-arg]
        output = self.attn_impl.postprocess_output(output, ctx_attn_metadata)

        # The replicated rows trail the sequence-parallel video rows; their heads gather back across ranks.
        replicated_output = None
        if has_replicated:
            replicated_output = sequence_model_parallel_all_gather(output[:, original_seq_len:].contiguous(), dim=2)
            output = output[:, :original_seq_len]
        output = _scatter_sequence(output, padded_len, pad_seq_len, joint_index)
        if joint_index is not None:
            return output[:, :seq_len], output[:, seq_len:]
        return output, replicated_output


class LocalAttention(_BackendAttention):
    """Attention layer.
    """

    def __init__(self,
                 num_heads: int,
                 head_size: int,
                 num_kv_heads: int | None = None,
                 softmax_scale: float | None = None,
                 causal: bool = False,
                 supported_attention_backends: tuple[AttentionBackendEnum, ...]
                 | None = None,
                 default_backend: AttentionBackendEnum | None = None,
                 **extra_impl_args) -> None:
        super().__init__()
        self._init_backend(
            num_heads, head_size, num_kv_heads, softmax_scale,
            dict(supported_attention_backends=supported_attention_backends, default_backend=default_backend),
            dict(causal=causal, **extra_impl_args))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # Check input shapes
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, "Expected 4D tensors"

        ctx_attn_metadata = get_forward_context().attn_metadata

        if freqs_cis is not None:
            cos, sin = freqs_cis
            q = _apply_rotary_emb(q, cos, sin, is_neox_style=False)
            k = _apply_rotary_emb(k, cos, sin, is_neox_style=False)

        return self.attn_impl.forward(q, k, v, ctx_attn_metadata)
