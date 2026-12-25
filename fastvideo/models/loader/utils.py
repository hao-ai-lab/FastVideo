# SPDX-License-Identifier: Apache-2.0
"""Utilities for selecting and loading models."""
import contextlib
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import Any

import torch

from fastvideo.logger import init_logger

logger = init_logger(__name__)


@contextlib.contextmanager
def set_default_torch_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def get_param_names_mapping(mapping_dict: dict[str, str]) -> Callable[[str], tuple[str, Any, Any]]:
    """Build a function mapping a source name to ``(target name, merge index, tensors to merge)``.

    ``mapping_dict`` maps regex patterns to a replacement or a ``(replacement, merge index, count)`` tuple; the first
    matching pattern wins and unmatched names pass through.
    """

    def _map(name: str) -> tuple[str, Any, Any]:
        for pat, target in mapping_dict.items():
            if re.match(pat, name):
                if isinstance(target, tuple):
                    repl, merge_idx, total = target[0], target[1], target[2]
                else:
                    repl, merge_idx, total = target, None, None
                return re.sub(pat, repl, name), merge_idx, total
        return name, None, None

    return _map


def hf_to_custom_state_dict(
    hf_param_sd: dict[str, torch.Tensor] | Iterator[tuple[str, torch.Tensor]],
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    skip_names: set[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[str, Any, Any]]]:
    """Convert a Hugging Face state dict; also returns the custom -> ``(HF name, merge index, count)`` mapping."""
    mapped_sd: dict[str, torch.Tensor] = {}
    pending_merges: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    reverse_map: dict[str, tuple[str, Any, Any]] = {}

    entries = hf_param_sd.items() if isinstance(hf_param_sd, dict) else hf_param_sd
    for src_name, tensor in entries:
        dst_name, merge_idx, total = param_names_mapping(src_name)
        if skip_names and dst_name in skip_names:
            # Release the source tensor immediately instead of retaining every
            # skipped AdaLN projection in the drained dict (24 GiB on OmniRef).
            continue
        reverse_map[dst_name] = (src_name, merge_idx, total)
        if merge_idx is not None:
            bucket = pending_merges[dst_name]
            bucket[merge_idx] = tensor
            if len(bucket) != total:
                continue
            tensor = torch.cat([bucket[i] for i in range(total)], dim=0)
            del pending_merges[dst_name]
        mapped_sd[dst_name] = tensor
    return mapped_sd, reverse_map
