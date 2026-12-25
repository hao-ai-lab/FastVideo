# SPDX-License-Identifier: Apache-2.0
# ([32, 64, ..., 256]) was copied from FlashAttentionBackend in the

import torch
from dataclasses import dataclass
from torch.nn import functional as F
from fastvideo.attention.backends.abstract import (AttentionBackend, AttentionImpl, AttentionMetadata,
                                                   AttentionMetadataBuilder, PackedSequenceMetadata)
from fastvideo.logger import init_logger

logger = init_logger(__name__)


class SDPABackend(AttentionBackend):

    accept_output_buffer: bool = True

    @staticmethod
    def get_supported_head_sizes() -> list[int] | None:
        # None means "no restriction": SDPA is head-size agnostic (the math
        # backend handles any size, e.g. CLIP vision encoders' 80, and the
        # fused kernels fall back internally when they cannot).
        return None

    @staticmethod
    def get_name() -> str:
        return "TORCH_SDPA"

    @staticmethod
    def get_impl_cls() -> type["SDPAImpl"]:
        return SDPAImpl


@dataclass
class SDPAMetadata(AttentionMetadata):
    current_timestep: int
    attn_mask: torch.Tensor | None = None
    # The mask is exactly native causal attention, with no additional padding.
    is_causal: bool = False


class SDPAMetadataBuilder(AttentionMetadataBuilder):

    def __init__(self):
        pass

    def prepare(self):
        pass

    def build(  # type: ignore
            self,
            current_timestep: int,
            attn_mask: torch.Tensor,
    ) -> SDPAMetadata:
        # Store the mask exactly as passed: call sites (HYWorld, HunyuanVideo15)
        # build SDPAMetadata while the layer's selector may pick FLASH_ATTN, and
        # the shared convention for padding masks is the tokenizer-style 2D
        # [batch, key_len]. _normalize_attn_mask_for_sdpa reshapes for torch.sdpa.
        return SDPAMetadata(current_timestep=current_timestep, attn_mask=attn_mask)


def _normalize_attn_mask_for_sdpa(
    attn_mask: torch.Tensor | None,
    query: torch.Tensor,
    key: torch.Tensor,
) -> torch.Tensor | None:
    if attn_mask is None:
        return None

    attn_mask = attn_mask.to(device=query.device)
    # F.scaled_dot_product_attention only accepts bool or float masks;
    # tokenizers commonly produce int64 0/1 padding masks.
    if attn_mask.dtype != torch.bool and not attn_mask.dtype.is_floating_point:
        attn_mask = attn_mask != 0

    key_len = key.shape[-2]
    if attn_mask.shape[-1] > key_len:
        raise ValueError("Invalid attention mask length for SDPA: "
                         f"expected at most {key_len}, got {attn_mask.shape[-1]}")
    if attn_mask.shape[-1] < key_len:
        # Front-pad as "attend": double-stream layouts (HYWorld) prepend
        # non-text tokens the tokenizer mask does not cover.
        valid_value = True if attn_mask.dtype == torch.bool else 0.0
        attn_mask = F.pad(attn_mask, (key_len - attn_mask.shape[-1], 0), value=valid_value)

    if attn_mask.dim() == 2:
        # In-tree producers pass 2D [batch, key_len] padding masks; lift to a
        # broadcastable [batch, 1, 1, key_len] here so torch.sdpa does not
        # reinterpret 2D as its documented [query_len, key_len] broadcast.
        return attn_mask[:, None, None, :]
    if attn_mask.dim() == 3:
        return attn_mask[:, None, :, :]
    if attn_mask.dim() == 4:
        return attn_mask
    raise ValueError(f"Unsupported attention mask shape for SDPA: {attn_mask.shape}")


class SDPAImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: SDPAMetadata,
    ) -> torch.Tensor:
        packed_sequence = getattr(attn_metadata, "packed_sequence", None) if attn_metadata is not None else None
        if packed_sequence is not None:
            if not isinstance(packed_sequence, PackedSequenceMetadata):
                raise TypeError("packed_sequence must be PackedSequenceMetadata")
            if getattr(attn_metadata, "attn_mask", None) is not None:
                raise ValueError("Packed SDPA uses document boundaries and cannot also take an attention mask")
            if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
                raise ValueError("Packed SDPA expects flattened Q/K/V with physical batch size 1")
            query_tokens, key_value_tokens = packed_sequence.total_query_tokens, packed_sequence.total_key_value_tokens
            pad_tokens = packed_sequence.pad_tokens
            if query.shape[1] != query_tokens + pad_tokens:
                raise ValueError("Packed SDPA query length does not match its document lengths plus padding: "
                                 f"{query.shape[1]} != {query_tokens} + {pad_tokens}")
            if key.shape[1] != key_value_tokens + pad_tokens or value.shape[1] != key.shape[1]:
                raise ValueError("Packed SDPA key/value lengths do not match their document lengths")

            # A block-diagonal [total,total] mask is prohibitive for H3. Run
            # one exact SDPA call per logical document and concatenate. These
            # lengths are host metadata, so this introduces no CUDA sync.
            # Trailing capacity rows are never passed as queries or keys.
            outputs = []
            query_start = key_start = 0
            for query_length, key_length in zip(packed_sequence.query_lengths,
                                                packed_sequence.key_value_lengths,
                                                strict=True):
                outputs.append(
                    self._sdpa(query[:, query_start:query_start + query_length],
                               key[:, key_start:key_start + key_length], value[:, key_start:key_start + key_length]))
                query_start += query_length
                key_start += key_length
            output = torch.cat(outputs, dim=1)
            return F.pad(output, (0, 0, 0, 0, 0, pad_tokens)) if pad_tokens else output

        attn_mask = getattr(attn_metadata, "attn_mask", None) if attn_metadata is not None else None
        return self._sdpa(query, key, value, attn_mask)

    def _sdpa(self,
              query: torch.Tensor,
              key: torch.Tensor,
              value: torch.Tensor,
              attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        """torch SDPA on ``[batch, seq_len, heads, head_dim]`` tensors."""
        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        kwargs = {
            "attn_mask": _normalize_attn_mask_for_sdpa(attn_mask, query, key),
            "dropout_p": self.dropout,
            "is_causal": self.causal,
            "scale": self.softmax_scale,
        }
        if query.shape[1] != key.shape[1]:
            kwargs["enable_gqa"] = True
        return F.scaled_dot_product_attention(query, key, value, **kwargs).transpose(1, 2)
