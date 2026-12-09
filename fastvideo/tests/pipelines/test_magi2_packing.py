# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 packing and a CPU forward of a reduced preview DiT."""

from __future__ import annotations

import torch

from fastvideo.models.dits.magi2.layers import Modality
from fastvideo.pipelines.basic.magi2.packing import Magi2RefImage, Magi2Sample, pack, unpack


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


def test_pack_reference_image_block():
    samples = _samples()
    gen = torch.Generator().manual_seed(1)
    image = torch.randn(48, 1, 2, 3, generator=gen)
    special = torch.randn(32, generator=gen)
    for sample in samples:
        sample.ref_images = [Magi2RefImage(latent=image, special_token=special)]
    packed = pack(samples)
    n_video, n_image = 2 * 3 * 4, 2 * 3
    base = n_video + 7 + 5
    assert packed.seqlens == [base + 1 + n_image, n_video + 7 + 3 + 1 + n_image]
    # [special token (text) | image tokens (video)] after the text.
    assert packed.modality[base] == Modality.TEXT
    assert (packed.modality[base + 1:base + 1 + n_image] == Modality.VIDEO).all()
    assert torch.equal(packed.tokens[base, :32], special)
    assert torch.equal(packed.tokens[base + 1:base + 1 + n_image, :48], image.reshape(48, n_image).T)
    # Past the clip on the time axis (T + 2), with diffusion time 0.
    assert (packed.coords[base:base + 1 + n_image, 0] == 2 + 2).all()
    assert torch.equal(packed.coords[base, 1:3], torch.tensor([-1.0, -1.0]))
    assert torch.equal(packed.time_tokens[base + 1, :32], torch.ones(32))
    # Unpacking still returns the clip only.
    videos, audios = unpack(packed, packed.tokens)
    for sample, video, audio in zip(samples, videos, audios):
        assert torch.equal(video, sample.video)
        assert torch.equal(audio, sample.audio)


def test_figure_reference_hint():
    import json

    from fastvideo.pipelines.basic.magi2.prompt import normalize_prompt
    from fastvideo.pipelines.basic.magi2.reference_image import FIGURE_TOKEN, add_figure_reference

    assert add_figure_reference("A cat.") == "A cat.reference_layer:The first frame refers to <Figure 1>"
    structured = add_figure_reference(json.dumps({"global_layer": {"context": "A rainy street"}}))
    assert json.loads(structured)["reference_layer"] == ["The first frame refers to <Figure 1>"]
    assert FIGURE_TOKEN in normalize_prompt(structured)


def test_reference_image_preprocessing_letterboxes():
    import PIL.Image

    from fastvideo.pipelines.basic.magi2.reference_image import preprocess_reference_image

    # 16:9 at 540p: long edge 896, floored to multiples of 32 -> 480x896.
    pixels = preprocess_reference_image(PIL.Image.new("RGB", (1920, 1080), (0, 0, 0)), 512, 896)
    assert pixels.shape == (1, 3, 1, 480, 896) and pixels.dtype == torch.float32
    # Portrait keeps its aspect: long edge 896, short edge floored to 384.
    pixels = preprocess_reference_image(PIL.Image.new("RGB", (300, 700), (0, 0, 0)), 512, 896)
    assert pixels.shape == (1, 3, 1, 896, 384)
    # "square" letterboxes into 320x320 on white instead of cropping.
    pixels = preprocess_reference_image(PIL.Image.new("RGB", (300, 700), (0, 0, 0)),
                                        512,
                                        896,
                                        ref_image_type="square")
    assert pixels.shape == (1, 3, 1, 320, 320)
    assert pixels[..., 0].max() == 1.0 and pixels[..., 160].min() == -1.0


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
