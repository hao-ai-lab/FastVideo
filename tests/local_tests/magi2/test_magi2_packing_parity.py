# SPDX-License-Identifier: Apache-2.0
"""The FastVideo MAGI-2 packer reproduces the official ``Magi2DataProxy``.

Compares the packed tokens, RoPE coordinates, modality ids, timestep
sinusoids and segment lengths of one CFG step (cond + uncond with different
text lengths), and the unpacking of a model output.
"""

from __future__ import annotations

import torch

from fastvideo.pipelines.basic.magi2.packing import Magi2Sample, pack, unpack


@torch.no_grad()
def test_pack_matches_official_data_proxy():
    from tests.local_tests.helpers.magi2_official import import_official
    proxy_mod = import_official("inference.pipeline.preview_data_proxy")
    cfg_mod = import_official("inference.common.magi2_config")
    sampler_mod = import_official("inference.pipeline.sampler")

    gen = torch.Generator().manual_seed(0)
    latent = torch.randn(1, 48, 5, 6, 10, generator=gen)
    audio = torch.randn(1, 37, 64, generator=gen)
    txt = torch.randn(1, 23, 5120, generator=gen).bfloat16()
    null_txt = torch.randn(1, 17, 5120, generator=gen).bfloat16()
    timestep = torch.tensor(873.4, dtype=torch.float32)

    sampler = sampler_mod.Magi2PreviewSampler(model=None, data_proxy=None, device="cpu", dtype=torch.bfloat16)
    model_input = sampler.prepare_model_input(latent=latent,
                                              audio_latent=audio,
                                              txt_feat=txt,
                                              null_txt_feat=null_txt,
                                              ref_audio_feat=torch.zeros(1, 0, 64),
                                              t=timestep,
                                              cfg_config=proxy_mod.CFGConfig())
    proxy = proxy_mod.Magi2DataProxy(cfg_mod.DataProxyConfig())
    ref_x, ref_coords, ref_modality, ref_varlen, ref_time = proxy.process_input(model_input)

    t_norm = timestep.to(torch.float32) / 1000.0
    packed = pack([
        Magi2Sample(video=latent[0], audio=audio[0], text=txt[0], t=t_norm),
        Magi2Sample(video=latent[0], audio=audio[0], text=null_txt[0], t=t_norm),
    ])
    assert torch.equal(packed.tokens, ref_x)
    assert torch.equal(packed.coords, ref_coords)
    assert torch.equal(packed.modality, ref_modality)
    assert torch.equal(packed.time_tokens, ref_time)
    assert packed.seqlens == ref_varlen.cu_seqlens_q.diff().tolist()

    fake_out = torch.randn(ref_x.shape[0], 64, generator=gen)
    ref_video, ref_audio = proxy.process_output(fake_out)
    videos, audios = unpack(packed, fake_out)
    assert torch.equal(torch.stack(videos), ref_video)
    assert torch.equal(torch.stack(audios), ref_audio)


def test_prompt_normalization_matches_official():
    import json

    from tests.local_tests.helpers.magi2_official import import_official
    qwen = import_official("inference.model.qwen35")

    from fastvideo.pipelines.basic.magi2.prompt import normalize_prompt
    structured = json.dumps({
        "global_layer": {
            "context": "A rainy street at night",
            "description": "Neon signs reflect on wet asphalt.",
            "aesthetics": {
                "style": "cinematic",
                "mood_atmosphere": "moody"
            },
            "audio_baseline": {
                "ambience": "rain",
                "dialogue": {
                    "language": "en",
                    "speaker_tags": ["A"]
                }
            },
        },
        "dynamic_layer": {
            "timeline_segments": [{
                "segment_basic_info": {
                    "timestamp_range": "0-5s",
                    "segment_description": "A car passes."
                },
                "audio": {
                    "dialogue_lines": [{
                        "speaker": "A",
                        "text": "Look out!",
                        "timestamp": "2s"
                    }]
                },
            }]
        },
    })
    for prompt in (structured, "A cat playing piano.", "[1, 2]"):
        encoder = qwen.Qwen35TextEncoder.__new__(qwen.Qwen35TextEncoder)
        assert normalize_prompt(prompt) == encoder._normalize_prompt(prompt)
