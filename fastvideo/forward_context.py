# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/forward_context.py
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from fastvideo.logger import init_logger

if TYPE_CHECKING:
    from fastvideo.attention import AttentionMetadata
    from fastvideo.pipelines import ForwardBatch

logger = init_logger(__name__)

track_batchsize: bool = False
last_logging_time: float = 0
forward_start_time: float = 0
batchsize_logging_interval: float = 1000
batchsize_forward_time: defaultdict = defaultdict(list)


@dataclass
class ForwardContext:
    current_timestep: int
    attn_metadata: "AttentionMetadata"
    forward_batch: Optional["ForwardBatch"] = None


_forward_context: Optional["ForwardContext"] = None


def get_forward_context() -> "ForwardContext":
    assert _forward_context is not None, (
        "Forward context is not set. Please use `set_forward_context` to set the forward context.")
    return _forward_context


def _record_batchsize_timing(attn_metadata, start_ts: float) -> None:
    global last_logging_time
    if hasattr(attn_metadata, "num_prefill_tokens"):
        bs = attn_metadata.num_prefill_tokens + attn_metadata.num_decode_tokens
    else:
        bs = attn_metadata.num_input_tokens
    now = time.perf_counter()
    batchsize_forward_time[bs].append((now - start_ts) * 1000.0)
    if now - last_logging_time <= batchsize_logging_interval:
        return
    last_logging_time = now
    summary = [
        (size, len(samples), round(torch.quantile(torch.tensor(samples), q=0.5).item(), 2))
        for size, samples in batchsize_forward_time.items()
        if len(samples) > 1  # a single sample can be a cudagraph / profiling run
    ]
    summary.sort(key=lambda item: item[1], reverse=True)
    if summary:
        logger.info("Batchsize forward time stats (batchsize, count, median_time(ms)): %s", summary)


@contextmanager
def set_forward_context(current_timestep, attn_metadata, forward_batch: Optional["ForwardBatch"] = None):
    """A context manager that stores the current forward context,
    can be attention metadata, etc.
    Here we can inject common logic for every model forward pass.
    """
    global forward_start_time, _forward_context
    measure = track_batchsize and attn_metadata is not None
    if measure:
        forward_start_time = time.perf_counter()
    previous = _forward_context
    _forward_context = ForwardContext(
        current_timestep=current_timestep,
        attn_metadata=attn_metadata,
        forward_batch=forward_batch,
    )
    try:
        yield
    finally:
        if measure:
            _record_batchsize_timing(attn_metadata, forward_start_time)
        _forward_context = previous
