# SPDX-License-Identifier: Apache-2.0
"""Self-attention K/V cache for causal (chunk-by-chunk) Wan on MLX."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx


class WanCausalKVCache:
    """One block's post-norm, post-rotary keys and values, addressed by absolute token index.

    Every forward writes its chunk at ``current_start``, so the denoise steps of a
    chunk, and the final clean-context pass, overwrite the same slot. This is the
    ``local_attn_size=-1`` behaviour of ``CausalWanSelfAttention``: nothing is evicted.
    """

    def __init__(self, max_tokens: int) -> None:
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}.")
        self.max_tokens = max_tokens
        self.end = 0
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

    def update(self, keys: mx.array, values: mx.array, current_start: int) -> tuple[mx.array, mx.array]:
        """Store a ``[batch, tokens, heads, head_dim]`` chunk and return everything up to its end."""
        import mlx.core as mx

        current_end = current_start + keys.shape[1]
        if not 0 <= current_start <= self.end:
            raise ValueError(f"chunk starts at token {current_start}, but the cache holds {self.end} tokens.")
        if current_end < self.end:
            raise ValueError(f"chunk ends at token {current_end}, before the cached end {self.end}.")
        if current_end > self.max_tokens:
            raise ValueError(f"chunk ends at token {current_end}, past the cache size of {self.max_tokens}.")
        if self.keys is None or self.values is None:
            shape = (keys.shape[0], self.max_tokens, *keys.shape[2:])
            self.keys = mx.zeros(shape, dtype=keys.dtype)
            self.values = mx.zeros(shape, dtype=values.dtype)
        self.keys[:, current_start:current_end] = keys
        self.values[:, current_start:current_end] = values
        self.end = current_end
        return self.keys[:, :current_end], self.values[:, :current_end]

    @property
    def state(self) -> list[mx.array]:
        """Arrays to ``mx.eval`` after a pass whose model output is discarded."""
        return [array for array in (self.keys, self.values) if array is not None]
