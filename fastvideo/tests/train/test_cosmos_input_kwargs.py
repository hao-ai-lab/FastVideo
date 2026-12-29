# SPDX-License-Identifier: Apache-2.0
"""Check the Cosmos training padding mask without loading a checkpoint."""

import pytest
import torch

from fastvideo.train.models.cosmos import CosmosModel


@pytest.mark.parametrize("batch", [1, 3])
def test_cosmos_padding_mask_matches_the_latent_batch(batch: int) -> None:
    model = CosmosModel.__new__(CosmosModel)
    latents = torch.randn(batch, 16, 3, 8, 12, dtype=torch.bfloat16)
    kwargs = model._build_distill_input_kwargs(
        latents,
        torch.ones(batch),
        {"encoder_hidden_states": torch.zeros(batch, 4, 32)},
    )

    # Cosmos appends the spatial mask to each example before patch embedding.
    mask = kwargs["padding_mask"]
    assert mask.shape == (batch, 1, 8, 12)
    assert mask.device == latents.device
    assert mask.dtype == latents.dtype
    assert torch.count_nonzero(mask) == 0
