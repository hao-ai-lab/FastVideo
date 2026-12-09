# SPDX-License-Identifier: Apache-2.0
"""Check P-JiT's sampler against release arithmetic without loading a checkpoint."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fastvideo.configs.pipelines.pjit import PJiTPipelineConfig
from fastvideo.pipelines.basic.pjit import stages
from fastvideo.pipelines.lazy_module import LazyModule
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


class _Predictor:

    def __init__(self, num_images):
        self.num_images = num_images

    def __call__(self, *, x_t, t, text, text_lens):
        batch_size = self.num_images
        assert x_t.dtype == torch.float32 and torch.equal(x_t, x_t.bfloat16().float())
        assert x_t.shape[0] == 2 * batch_size and torch.equal(x_t[:batch_size], x_t[batch_size:])
        assert t.shape == (2 * batch_size,) and (t == t[0]).all()
        assert text.shape == (2 * batch_size, 4, 2) and text.dtype == torch.bfloat16
        assert text_lens.dtype == torch.int32 and text_lens.tolist() == [2] * batch_size + [1] * batch_size
        assert not text[:, 2:].count_nonzero() and not text[batch_size:, 1:].count_nonzero()
        offset = (text.float().sum(dim=(1, 2)) / 20)[:, None, None, None, None]
        channel = torch.tensor([-1., 0.5, 2.]).view(1, 3, 1, 1, 1)
        return (.13 * x_t + offset * channel + (t.float() / 1000).view(-1, 1, 1, 1, 1) * .01).bfloat16()


@pytest.mark.parametrize(("seeds", "source"), [
    ([19], "seed"), ([19, 20], "seed"), ([20, 19], "seeds"), ([19, 20], "latents"),
])
def test_euler_apg_matches_release_sampler(monkeypatch, seeds, source):
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: torch.device("cpu"))
    config = PJiTPipelineConfig(apg_eta=.2, apg_rescale=.4)
    config.dit_config.arch_config.text_len = 4
    config.dit_config.arch_config.text_dim = 2
    args = SimpleNamespace(pipeline_config=config, dit_cpu_offload=False, enable_stage_verification=True)
    batch = ForwardBatch(data_type="image",
                         height=2,
                         width=3,
                         seed=19,
                         num_videos_per_prompt=len(seeds),
                         num_inference_steps=4,
                         guidance_scale=1.6,
                         prompt_embeds=[torch.tensor([[[.5, 1.5], [-.5, .3]]], dtype=torch.float32)],
                         negative_prompt_embeds=[torch.tensor([[.7, -.8]], dtype=torch.bfloat16)],
                         return_trajectory_latents=True,
                         return_trajectory_decoded=True)
    if source == "seeds":
        batch.seeds = seeds
    if source == "latents":
        batch.latents = 4 * torch.stack([
            torch.randn((3, 1, 2, 3), generator=torch.Generator().manual_seed(seed)) for seed in seeds
        ])
        batch.seed = None
    out = stages.PJiTDenoisingStage(_Predictor(len(seeds)))(batch, args)
    # Linum sampler.py @ 9540393 with seeds [19, 20], this toy predictor, and native CPU seeded noise.
    release = {
        19: [144, 125, 141, 89, 124, 95, 159, 152, 166, 153, 121, 131, 174, 174, 148, 157, 151, 160],
        20: [121, 122, 99, 111, 80, 113, 97, 149, 152, 128, 111, 131, 170, 145, 196, 169, 147, 173],
    }
    assert out.output.shape == (len(seeds), 3, 1, 2, 3)
    assert out.output.dtype == torch.uint8
    assert out.output.flatten(start_dim=1).tolist() == [release[seed] for seed in seeds]
    assert out.trajectory_timesteps.tolist() == [1000, 750, 500, 250]
    assert out.trajectory_latents.shape == (len(seeds), 4, 3, 1, 2, 3)
    assert torch.equal(out.trajectory_decoded[-1], out.output.float() / 255)


@pytest.mark.parametrize("lazy", [False, True])
def test_denoising_releases_eager_offload_on_interrupt(monkeypatch, lazy):
    device = torch.device("cpu")
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: device)
    load, unload = Mock(), Mock()
    monkeypatch.setattr(stages.pinned_offload, "load", load)
    monkeypatch.setattr(stages.pinned_offload, "unload", unload)
    transformer = torch.nn.Linear(1, 1)
    materialize = Mock(return_value=transformer)
    stage = stages.PJiTDenoisingStage(LazyModule("transformer", materialize) if lazy else transformer)
    stage.interrupt = True
    config = PJiTPipelineConfig()
    config.dit_config.arch_config.text_dim = 2
    args = SimpleNamespace(pipeline_config=config, dit_cpu_offload=True, pin_cpu_memory=False)
    batch = ForwardBatch(data_type="image",
                         height=2,
                         width=3,
                         seed=19,
                         num_inference_steps=1,
                         prompt_embeds=[torch.ones(1, 2)],
                         negative_prompt_embeds=[torch.ones(1, 2)])

    with pytest.raises(InterruptedError):
        stage(batch, args)

    materialize.assert_not_called()
    if lazy:
        load.assert_not_called()
        unload.assert_not_called()
    else:
        load.assert_called_once_with(transformer, device, pin=False)
        unload.assert_called_once_with(transformer)


def test_cpu_noise_obeys_reference_seed_modulo():
    shape = (1, 3, 1, 8, 9)
    device = torch.device("cpu")
    expected = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(5), dtype=torch.float32,
                           device=device)
    assert torch.equal(stages._pixel_noise(shape, 5, device), expected)
    assert torch.equal(stages._pixel_noise(shape, (1 << 32) + 5, device), expected)
    assert not torch.equal(stages._pixel_noise(shape, 6, device), expected)


@pytest.mark.parametrize("output", [torch.zeros(1, 3, 1, 2, 3), torch.zeros(2, 3, 1, 2, 3, dtype=torch.uint8)])
def test_denoising_verification_requires_one_uint8_rgb_frame_per_image(output):
    batch = ForwardBatch(data_type="image", height=2, width=3, output=output)
    result = stages.PJiTDenoisingStage(None).verify_output(batch, SimpleNamespace())
    assert result.get_failed_fields() == ["output"]


@pytest.mark.parametrize("enable_stage_verification", [False, True])
@pytest.mark.parametrize(("overrides", "message"), [
    ({"num_frames": 2}, "num_frames=1"),
    ({"num_videos_per_prompt": 0}, "positive integer"),
    ({"references": ["reference.png"]}, "without image or video conditioning"),
    ({"last_image": torch.zeros(3, 1, 1)}, "without image or video conditioning"),
    ({"prompt": ["coast", "city"]}, "one caption"),
    ({"prompt_embeds": [torch.zeros(1, 4)]}, "floating-point caption embedding"),
    ({"num_inference_steps": 0}, "positive integer number of Euler steps"),
    ({"sigmas": [1., .125]}, "uniform Euler schedule"),
    ({"guidance_scale": float("nan")}, "guidance_scale must be finite"),
    ({"guidance_scale_2": 8.}, "adaptive projected guidance"),
    ({"true_cfg_scale": 3.}, "adaptive projected guidance"),
    ({"guidance_rescale": .2}, "adaptive projected guidance"),
    ({"use_embedded_guidance": True}, "adaptive projected guidance"),
    ({"max_sequence_length": 0}, "max_sequence_length"),
    ({"max_sequence_length": 257}, "max_sequence_length"),
    ({"max_sequence_length": 1, "prompt_embeds": [torch.zeros(2, 7680)]}, "exceeds max_sequence_length"),
    ({"height": 32 * 1024 + 1}, "RoPE table length"),
])
def test_pjit_rejects_invalid_requests_before_encoding(overrides, message, enable_stage_verification):
    args = SimpleNamespace(pipeline_config=PJiTPipelineConfig(), enable_stage_verification=enable_stage_verification)
    batch = ForwardBatch(**({"data_type": "image", "height": 33, "width": 65, "prompt": "coast"} | overrides))
    with pytest.raises(ValueError, match=message):
        stages.PJiTInputValidationStage()(batch, args)


def test_pjit_validation_accepts_odd_image_dimensions():
    args = SimpleNamespace(pipeline_config=PJiTPipelineConfig(), enable_stage_verification=True)
    batch = ForwardBatch(data_type="image", height=33, width=65, prompt="coast")
    assert stages.PJiTInputValidationStage()(batch, args) is batch


def test_prompt_and_negative_caption_use_requested_token_limit(monkeypatch):
    device = torch.device("cpu")
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: device)
    encoder = torch.nn.Linear(1, 1)
    tokenizer = object()
    conditioner = Mock(return_value=[torch.ones(2, 4)])
    factory = Mock(return_value=conditioner)
    monkeypatch.setattr(stages, "PJiTTextConditioner", factory)
    config = PJiTPipelineConfig()
    config.dit_config.arch_config.text_dim = 4
    args = SimpleNamespace(pipeline_config=config, enable_stage_verification=True)
    batch = ForwardBatch(data_type="image", prompt="coast", negative_prompt="city", max_sequence_length=32)
    stages.PJiTTextEncodingStage(encoder, tokenizer)(batch, args)
    factory.assert_called_once_with(encoder, tokenizer, config.dit_config.arch_config.text_layers, 32, device=device)
    assert [call.args for call in conditioner.call_args_list] == [(["coast"],), (["city"],)]
