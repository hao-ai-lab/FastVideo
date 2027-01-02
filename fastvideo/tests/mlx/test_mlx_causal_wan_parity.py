# SPDX-License-Identifier: Apache-2.0
"""Causal Wan parity: MLX chunk-by-chunk forward vs ``CausalWanTransformer3DModel``.

Both sides run the same rollout with tiny random weights: each chunk takes two noisy
passes and then a clean-context pass at timestep 0, all writing the same cache slot.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("mlx.core", reason="MLX is required for causal Wan parity tests")

import fastvideo.envs as envs  # noqa: E402
from fastvideo.forward_context import set_forward_context  # noqa: E402
from fastvideo.mlx_runtime.causal_kv_cache import WanCausalKVCache  # noqa: E402
from fastvideo.models.wan.causal_transformer import CausalWanTransformer3DModel  # noqa: E402
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch  # noqa: E402
from fastvideo.tests.mlx.tiny_wan import (  # noqa: E402
    SEED,
    TINY_ARCH,
    build_hf_config,
    build_tiny_wan_config,
    initialize_model_parameters,
    mlx_dit_from_torch_model,
    mlx_rotary_embeddings,
)

FP32_ATOL = 2e-4
FP32_RTOL = 2e-4

NUM_CHUNKS = 3
CHUNK_FRAMES = 3
LATENT_SIZE = 8
FRAME_TOKENS = (LATENT_SIZE // 2)**2
MAX_TOKENS = NUM_CHUNKS * CHUNK_FRAMES * FRAME_TOKENS
TIMESTEPS = (1000, 500, 0)


def build_causal_torch_model() -> CausalWanTransformer3DModel:
    config = build_tiny_wan_config()
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        model = CausalWanTransformer3DModel(config=config, hf_config=build_hf_config(config))
    model = model.to(device="cpu", dtype=torch.float32)
    initialize_model_parameters(model)
    return model.eval()


def build_passes() -> list[tuple[int, int, torch.Tensor]]:
    """Return ``(chunk, timestep, latents)`` for every forward of the rollout."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    shape = (1, TINY_ARCH["in_channels"], CHUNK_FRAMES, LATENT_SIZE, LATENT_SIZE)
    return [(chunk, timestep, torch.randn(shape, generator=generator)) for chunk in range(NUM_CHUNKS)
            for timestep in TIMESTEPS]


def build_text(model: CausalWanTransformer3DModel) -> torch.Tensor:
    """Text padded to ``text_len``, which the causal PyTorch model does internally."""
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    text = torch.zeros(1, model.text_len, TINY_ARCH["text_dim"])
    text[:, :8] = torch.randn(1, 8, TINY_ARCH["text_dim"], generator=generator)
    return text


def torch_rollout(model, passes, text):
    heads, head_dim = TINY_ARCH["num_attention_heads"], TINY_ARCH["attention_head_dim"]
    # The model sizes its global window for 21 latent frames; the cache itself only needs this rollout.
    caches = [{
        "k": torch.zeros(1, MAX_TOKENS, heads, head_dim),
        "v": torch.zeros(1, MAX_TOKENS, heads, head_dim),
        "global_end_index": 0,
        "local_end_index": 0,
    } for _ in model.blocks]
    outputs = []
    with torch.no_grad(), set_forward_context(current_timestep=0,
                                              attn_metadata=None,
                                              forward_batch=ForwardBatch(data_type="dummy")):
        for chunk, timestep, latents in passes:
            outputs.append(
                model(latents,
                      text,
                      torch.full((1, 1), timestep, dtype=torch.long),
                      kv_cache=caches,
                      current_start=chunk * CHUNK_FRAMES * FRAME_TOKENS,
                      start_frame=chunk * CHUNK_FRAMES).numpy())
    return outputs, [(cache["k"].numpy(), cache["v"].numpy()) for cache in caches]


def mlx_rollout(model, passes, text):
    import mlx.core as mx

    dit = mlx_dit_from_torch_model(model, build_hf_config(build_tiny_wan_config()))
    caches = [WanCausalKVCache(MAX_TOKENS) for _ in dit.blocks]
    outputs = []
    for chunk, timestep, latents in passes:
        output = dit(mx.array(latents.numpy()),
                     mx.array(text.numpy()),
                     mx.array([float(timestep)]),
                     mlx_rotary_embeddings(latents, start_frame=chunk * CHUNK_FRAMES),
                     kv_caches=caches,
                     current_start=chunk * CHUNK_FRAMES * FRAME_TOKENS)
        mx.eval(output, [cache.state for cache in caches])
        outputs.append(np.array(output))
    return outputs, [(np.array(cache.keys), np.array(cache.values)) for cache in caches]


def test_causal_rollout_matches_torch_reference(distributed_setup) -> None:
    model = build_causal_torch_model()
    passes, text = build_passes(), build_text(model)

    torch_outputs, torch_caches = torch_rollout(model, passes, text)
    mlx_outputs, mlx_caches = mlx_rollout(model, passes, text)

    for (chunk, timestep, _), expected, actual in zip(passes, torch_outputs, mlx_outputs, strict=True):
        np.testing.assert_allclose(actual, expected, atol=FP32_ATOL, rtol=FP32_RTOL,
                                   err_msg=f"chunk {chunk}, timestep {timestep}")
    for layer, (expected_kv, actual_kv) in enumerate(zip(torch_caches, mlx_caches, strict=True)):
        for name, expected, actual in zip(("keys", "values"), expected_kv, actual_kv, strict=True):
            np.testing.assert_allclose(actual, expected, atol=FP32_ATOL, rtol=FP32_RTOL,
                                       err_msg=f"layer {layer} cached {name}")


def test_cache_rejects_gaps_rewinds_and_overflow() -> None:
    import mlx.core as mx

    chunk = mx.zeros((1, 4, 2, 8))
    cache = WanCausalKVCache(8)
    with pytest.raises(ValueError, match="holds 0 tokens"):
        cache.update(chunk, chunk, 4)
    cache.update(chunk, chunk, 0)
    cache.update(chunk, chunk, 4)
    with pytest.raises(ValueError, match="before the cached end"):
        cache.update(chunk, chunk, 0)
    with pytest.raises(ValueError, match="past the cache size"):
        cache.update(chunk, chunk, 8)
