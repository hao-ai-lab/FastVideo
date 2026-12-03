# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 packing and a CPU forward of a reduced preview DiT."""

from __future__ import annotations

import torch

from fastvideo.models.dits.magi2.layers import Modality
from fastvideo.pipelines.basic.magi2.packing import Magi2Sample, pack, unpack


def _samples():
    gen = torch.Generator().manual_seed(0)
    video = torch.randn(48, 2, 3, 4, generator=gen)
    audio = torch.randn(7, 64, generator=gen)
    return [
        Magi2Sample(video, audio, torch.randn(5, 32, generator=gen), t=torch.tensor(0.25)),
        Magi2Sample(video, audio, torch.randn(3, 32, generator=gen), t=torch.tensor(0.25)),
    ]


def test_pack_layout_and_roundtrip():
    samples = _samples()
    packed = pack(samples)
    n_video = 2 * 3 * 4
    assert packed.seqlens == [n_video + 7 + 5, n_video + 7 + 3]
    assert packed.tokens.shape == (sum(packed.seqlens), 64)
    first = packed.modality[:packed.seqlens[0]]
    assert (first[:n_video] == Modality.VIDEO).all()
    assert (first[n_video:n_video + 7] == Modality.AUDIO).all()
    assert (first[n_video + 7:] == Modality.TEXT).all()
    # Text sits at negative time positions; video and audio start at 0.
    text_t = packed.coords[n_video + 7:packed.seqlens[0], 0]
    assert torch.equal(text_t, torch.arange(-5, 0, dtype=text_t.dtype))
    # Text tokens carry diffusion time 0 (sinusoid of 0 is cos=1, sin=0).
    assert torch.equal(packed.time_tokens[n_video + 7, :32], torch.ones(32))

    videos, audios = unpack(packed, packed.tokens)
    for sample, video, audio in zip(samples, videos, audios):
        assert torch.equal(video, sample.video)
        assert torch.equal(audio, sample.audio)


def test_tiny_dit_forward_on_cpu(distributed_setup):
    from fastvideo.configs.models.dits.magi2 import Magi2PreviewArchConfig, Magi2PreviewConfig
    from fastvideo.models.dits.magi2 import Magi2PreviewTransformer

    arch = Magi2PreviewArchConfig(num_layers=3,
                                  hidden_size=768,
                                  num_query_groups=6,
                                  text_in_channels=32,
                                  mm_layers=(0, 2),
                                  moe_layers=(1, ),
                                  moe_num_experts=4,
                                  moe_top_k=2,
                                  moe_expert_intermediate_size=64,
                                  moe_shared_expert_intermediate_size=64,
                                  moe_modality_specific_expert_intermediate_size=64)
    model = Magi2PreviewTransformer(Magi2PreviewConfig(arch_config=arch))
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.normal_(0, 0.02 if param.dim() > 1 else 0.1)
    model.set_moe_backend("torch")
    packed = pack(_samples())
    with torch.no_grad():
        out = model(packed.tokens,
                    coords_mapping=packed.coords,
                    modality_mapping=packed.modality,
                    seqlens=packed.seqlens,
                    time_token_sequence=packed.time_tokens)
    assert out.shape == (packed.tokens.shape[0], 64)
    assert torch.isfinite(out).all()
    # Text rows produce no output.
    text_rows = packed.modality == Modality.TEXT
    assert (out[text_rows] == 0).all()
