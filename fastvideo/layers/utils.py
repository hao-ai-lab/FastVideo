# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/utils.py
import torch


def get_token_bin_counts_and_mask(
    tokens: torch.Tensor,
    vocab_size: int,
    num_seqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Extra trailing column absorbs padding indices equal to vocab_size.
    counts = tokens.new_zeros((num_seqs, vocab_size + 1), dtype=torch.long)
    counts.scatter_add_(1, tokens, torch.ones_like(tokens))
    valid_counts = counts[:, :vocab_size]
    return valid_counts, valid_counts.gt(0)
