from collections.abc import Callable
from typing import Optional

import torch


def and_masks(*mask_functions: Callable) -> Callable:
    """Returns a mask function that is the intersection of provided mask functions"""
    if not all(callable(fn) for fn in mask_functions):
        raise RuntimeError(f"All inputs should be callable mask_functions: {mask_functions}")

    def _combined(batch_idx, head_idx, q_idx, kv_idx):
        acc = q_idx.new_ones((), dtype=torch.bool)
        for fn in mask_functions:
            acc = acc & fn(batch_idx, head_idx, q_idx, kv_idx).to(acc.device)
        return acc

    return _combined


def causal_mask_function(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
    return kv_idx <= q_idx


def padding_mask_function(padding_mask: torch.Tensor) -> Callable:
    # The mask must already cover the max `kv_index` in dimension 1: it cannot be padded here because the final size is
    # unknown, and a try/except is not vectorizable on accelerator devices.
    def _mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
        return padding_mask[batch_idx, kv_idx]

    return _mask


def prepare_padding_mask(
    attention_mask: Optional[torch.Tensor],
    kv_length: int,
    kv_offset: int,
) -> Optional[torch.Tensor]:
    if attention_mask is None:
        return None
    extra = kv_length + kv_offset - attention_mask.shape[-1]
    if extra > 0:
        return torch.nn.functional.pad(attention_mask, (0, extra))
    return attention_mask


def _non_vmap_expansion_sdpa(batch_indices: torch.Tensor, head_indices: torch.Tensor, q_indices: torch.Tensor,
                             kv_indices: torch.Tensor):
    """Broadcast index-based mask functions over (b_idx, h_idx, q_idx, kv_idx) without relying on vmap.

    NOTE: This is limited to index based functions only and is not guaranteed to work otherwise.

    Reference:
        - https://github.com/huggingface/optimum-onnx/blob/c123e8f4fab61b54a8e0e31ce74462bcacca576e/optimum/exporters/onnx/model_patcher.py#L362-L365
    """
    return (batch_indices[:, None, None, None], head_indices[None, :, None, None], q_indices[None, None, :, None],
            kv_indices[None, None, None, :])


def sdpa_mask(
    batch_size: int,
    cache_position: torch.Tensor,
    kv_length: int,
    kv_offset: int = 0,
    mask_function: Callable = causal_mask_function,
    attention_mask: Optional[torch.Tensor] = None,
    local_size: Optional[int] = None,
    allow_is_causal_skip: bool = True,
    allow_is_bidirectional_skip: bool = False,
    allow_torch_fix: bool = True,
    use_vmap: bool = False,
    **kwargs,
) -> Optional[torch.Tensor]:
    """Create a boolean mask of shape `(batch_size, 1, query_length, kv_length)`; True means the element is attended to.

    `cache_position` holds the query indices, `kv_offset` the index of the first key/value state, and `attention_mask`
    the 2D padding mask of shape `(batch_size, number_of_seen_tokens + q_length)`. The remaining arguments are accepted
    for signature compatibility and have no effect. The default `mask_function` gives a lower-triangular causal mask.
    """
    q_length = cache_position.shape[0]
    padding_mask = prepare_padding_mask(attention_mask, kv_length, kv_offset)
    if padding_mask is not None:
        mask_function = and_masks(mask_function, padding_mask_function(padding_mask))

    device = cache_position.device
    # `arange + kv_offset` avoids data-dependent slicing (i.e. torch.compile friendly)
    mask = mask_function(*_non_vmap_expansion_sdpa(
        torch.arange(batch_size, device=device), torch.arange(1, device=device), cache_position,
        torch.arange(kv_length, device=device) + kv_offset))
    # Expand the mask to match batch size and query length if they weren't used in the mask function
    return mask.expand(batch_size, -1, q_length, kv_length)
