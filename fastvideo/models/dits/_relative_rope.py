# SPDX-License-Identifier: Apache-2.0


def relativistic_window_offsets(
    local_end_index: int,
    num_new_tokens: int,
    max_attention_size: int,
) -> tuple[int, int, int]:
    """Returns (window_len, query_lo, query_hi) into a position-0 RoPE table."""
    if num_new_tokens > max_attention_size:
        raise AssertionError(
            f"num_new_tokens ({num_new_tokens}) exceeds the attention window "
            f"({max_attention_size}); needs num_frames_per_block <= local_attn_size"
        )
    end = min(local_end_index, max_attention_size)
    return end, end - num_new_tokens, end
