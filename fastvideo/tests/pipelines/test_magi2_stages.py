# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 request checks, per-modality CFG, prompt normalization and loading guards (CPU only)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch

from fastvideo.configs.pipelines.magi2 import Magi2T2VConfig
from fastvideo.entrypoints.video_generator import VideoGenerator
from fastvideo.models.dits.magi2 import Magi2PreviewTransformer, attention, moe
from fastvideo.pipelines.basic.magi2 import stages
from fastvideo.pipelines.basic.magi2.magi2_pipeline import Magi2Pipeline
from fastvideo.pipelines.basic.magi2.prompt import normalize_prompt
from fastvideo.pipelines.basic.magi2.reference_image import preprocess_reference_image
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


def _args(**config):
    pipeline_config = Magi2T2VConfig()
    for name, value in config.items():
        setattr(pipeline_config, name, value)
    return SimpleNamespace(pipeline_config=pipeline_config)


def _batch(**overrides):
    fields = dict(data_type="video", prompt="a fox", seed=0, height=512, width=896, num_frames=125, fps=12.5,
                  num_inference_steps=2, guidance_scale=5.0)
    return ForwardBatch(**{**fields, **overrides})


def _validate(batch, args=None):
    return stages.Magi2InputValidationStage().forward(batch, args or _args())


def test_default_request_passes_and_gets_the_release_negative_prompt():
    batch = _validate(_batch())
    assert batch.do_classifier_free_guidance
    assert batch.negative_prompt == Magi2T2VConfig().negative_prompt


@pytest.mark.parametrize("overrides", [
    dict(num_frames=250, fps=25),
    dict(num_frames=125, fps=24),
    dict(num_frames=61),
])
def test_unsupported_timings_are_rejected(overrides):
    with pytest.raises(ValueError, match="125 frames at 12.5 fps"):
        _validate(_batch(**overrides))


def test_more_than_one_video_per_prompt_is_rejected():
    with pytest.raises(ValueError, match="num_videos_per_prompt=2"):
        _validate(_batch(num_videos_per_prompt=2))


@pytest.mark.parametrize("option", ["return_trajectory_latents", "return_trajectory_decoded"])
def test_trajectory_outputs_are_rejected(option):
    with pytest.raises(ValueError, match="denoising trajectory"):
        _validate(_batch(**{option: True}))


@pytest.mark.parametrize("video_scale, audio_scale, expected", [
    (5.0, 7.0, True),
    (1.0, 7.0, True),
    (5.0, 1.0, True),
    (1.0, 1.0, False),
])
def test_either_modality_enables_the_negative_branch(video_scale, audio_scale, expected):
    batch = _validate(_batch(guidance_scale=video_scale), _args(audio_guidance_scale=audio_scale))
    assert batch.do_classifier_free_guidance is expected


class _ConstantDiT:
    """Predicts 2 for the conditional sample's tokens and 1 for the unconditional one's."""

    def __call__(self, tokens, *, seqlens, **kwargs):
        out = torch.ones_like(tokens)
        out[:seqlens[0]] = 2.0
        return out


class _VelocityScheduler:
    """Returns the guided velocity as the next latent."""

    def set_timesteps(self, num_steps, device):
        self.timesteps = torch.tensor([500.0], device=device)

    def step(self, velocity, t, sample, return_dict):
        return (velocity, )


@pytest.mark.parametrize("video_scale, audio_scale", [(5.0, 7.0), (1.0, 7.0), (5.0, 1.0)])
def test_each_modality_uses_its_own_scale(monkeypatch, video_scale, audio_scale):
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: torch.device("cpu"))
    args = _args(audio_guidance_scale=audio_scale)
    batch = _validate(_batch(guidance_scale=video_scale), args)
    batch.prompt_embeds = [torch.zeros(1, 5, 32)]
    batch.negative_prompt_embeds = [torch.zeros(1, 3, 32)]
    batch.latents = torch.zeros(1, 48, 2, 3, 4)
    batch.audio_latents = torch.zeros(1, 7, 64)
    batch = stages.Magi2DenoisingStage(_ConstantDiT(), _VelocityScheduler()).forward(batch, args)
    # cond 2, uncond 1: guided = 1 + scale.
    assert torch.equal(batch.latents, torch.full_like(batch.latents, 1 + video_scale))
    assert torch.equal(batch.audio_latents, torch.full_like(batch.audio_latents, 1 + audio_scale))


def test_json_prompts_are_rendered_and_plain_text_is_kept():
    assert normalize_prompt("A red fox, 12.5 fps.") == "A red fox, 12.5 fps."
    assert normalize_prompt("42") == "42"
    rendered = normalize_prompt(
        json.dumps({"global_layer": {
            "objects_static": [{
                "object_id": "cup",
                "description": "white mug"
            }]
        }}))
    assert rendered == "objects:\n - cup | white mug"


@pytest.mark.parametrize("use_fsdp, sp_size, rejected", [(True, 2, True), (True, 1, False), (False, 2, False)])
def test_fsdp_inference_is_rejected_when_experts_are_split(monkeypatch, use_fsdp, sp_size, rejected):
    monkeypatch.setattr(ComposedPipelineBase, "load_modules", lambda self, args, loaded: dict(loaded))
    pipeline = object.__new__(Magi2Pipeline)
    args = SimpleNamespace(use_fsdp_inference=use_fsdp, sp_size=sp_size)
    modules = {"audio_vae": object()}
    if rejected:
        with pytest.raises(ValueError, match="use_fsdp_inference"):
            pipeline.load_modules(args, modules)
    else:
        assert pipeline.load_modules(args, modules) == modules


def test_loader_stages_the_sliced_checkpoint_on_cpu():
    assert Magi2PreviewTransformer._fastvideo_stage_weights_on_cpu


class _CudaTensor:
    """Just enough of a CUDA tensor to reach the fused-kernel branch."""

    is_cuda = True
    device = SimpleNamespace(index=0)
    dtype = torch.bfloat16
    shape = (2, 4, 8)

    def unsqueeze(self, dim):
        return self


def _kernel(monkeypatch, failures):
    calls = []

    def call(name, q, k, v, scale):
        calls.append(name)
        if name in failures:
            raise failures[name]
        return torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4)

    monkeypatch.setattr(attention, "_call_lse_kernel", call)
    return calls


def test_cached_attention_kernel_keeps_its_fallbacks(monkeypatch):
    monkeypatch.setattr(attention, "_lse_kernel_cache", {})
    x = _CudaTensor()
    failures = {"cudnn": RuntimeError("no kernel")}
    calls = _kernel(monkeypatch, failures)
    attention._attention_with_lse(x, x, x, 1.0)
    attention._attention_with_lse(x, x, x, 1.0)
    assert calls == ["cudnn", "flash", "flash"]

    # The cached kernel rejects a shape: the others are tried, and the cache keeps the usual kernel.
    failures.clear()
    failures["flash"] = RuntimeError("no kernel")
    attention._attention_with_lse(x, x, x, 1.0)
    assert calls[3:] == ["flash", "cudnn"]
    assert list(attention._lse_kernel_cache.values()) == ["flash"]


def test_attention_out_of_memory_is_not_retried(monkeypatch):
    monkeypatch.setattr(attention, "_lse_kernel_cache", {})
    x = _CudaTensor()
    calls = _kernel(monkeypatch, {"cudnn": torch.OutOfMemoryError("oom")})
    with pytest.raises(torch.OutOfMemoryError):
        attention._attention_with_lse(x, x, x, 1.0)
    assert calls == ["cudnn"]


def test_expert_loader_takes_this_rank_rows(monkeypatch):
    monkeypatch.setattr(moe, "get_sp_parallel_rank", lambda: 1)
    checkpoint = torch.arange(12.0).view(6, 2)
    param = torch.nn.Parameter(torch.empty(2, 2))
    load = moe._make_ep_weight_loader(6)
    load(param, checkpoint)
    assert torch.equal(param.data, checkpoint[2:4])
    with pytest.raises(ValueError, match="Expected 6 expert rows"):
        load(param, checkpoint[:4])


def test_fractional_fps_survives_the_single_pass_mp4_writer(tmp_path):
    av = pytest.importorskip("av")
    frames = [np.full((64, 64, 3), index, dtype=np.uint8) for index in range(25)]
    output = tmp_path / "video.mp4"
    audio = np.zeros((2, 2 * 44100), dtype=np.float32)
    assert VideoGenerator._save_video_with_audio_single_pass(str(output), frames, 12.5, audio, 44100)
    with av.open(str(output)) as container:
        video = container.streams.video[0]
        assert video.average_rate == 12.5
        assert float(video.duration * video.time_base) == pytest.approx(2.0)


@pytest.mark.parametrize("size, expected", [
    ((100, 4000), (896, 32)),
    ((4000, 100), (32, 896)),
    ((1, 4000), (896, 32)),
    ((896, 512), (512, 896)),
])
def test_narrow_reference_images_keep_one_block(size, expected):
    pixels = preprocess_reference_image(PIL.Image.new("RGB", size), 512, 896)
    assert tuple(pixels.shape) == (1, 3, 1, *expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_image_is_encoded_in_the_vae_dtype(monkeypatch, dtype):
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: torch.device("cpu"))

    class VAE(torch.nn.Module):
        shift_factor = torch.zeros(1)
        scaling_factor = torch.ones(1)

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 4, (1, 16, 16), stride=(1, 16, 16), dtype=dtype)

        def encode(self, pixels):
            return SimpleNamespace(mean=self.conv(pixels))

    args = _args()
    args.vae_cpu_offload = False
    batch = _batch(pil_image=PIL.Image.new("RGB", (896, 512)))
    batch = stages.Magi2ReferenceImageStage(VAE()).forward(batch, args)
    assert batch.image_latent.shape == (1, 4, 1, 32, 56)
    assert batch.image_latent.dtype == torch.float32


# "<Figure 1>" spans tokens 3-7; a limit of 2 cuts it off.
@pytest.mark.parametrize("limit, pooled", [(None, 5.0), (8, 5.0), (4, 3.0), (2, 0.0)])
def test_figure_token_pooling_uses_the_request_token_limit(monkeypatch, limit, pooled):
    prompt = "a fox <Figure 1>"

    def tokenizer(texts, *, max_length, **kwargs):
        offsets = [(i, i + 2) for i in range(0, len(prompt), 2)]
        return {"offset_mapping": torch.tensor([offsets[:max_length]])}

    def encode(self, batch, fastvideo_args):
        length = min(8, batch.max_sequence_length or 7000)
        batch.prompt_embeds = [torch.arange(float(length)).view(1, length, 1)]
        return batch

    monkeypatch.setattr(stages, "isolate_cjk_characters", lambda tokenizer: tokenizer)
    monkeypatch.setattr(stages.TextEncodingStage, "forward", encode)
    batch = _batch(prompt=prompt, max_sequence_length=limit)
    batch.image_latent = torch.zeros(1)
    batch = stages.Magi2TextEncodingStage([None], [tokenizer]).forward(batch, _args())
    assert batch.extra[stages.REF_SPECIAL_TOKENS_KEY].item() == pooled
