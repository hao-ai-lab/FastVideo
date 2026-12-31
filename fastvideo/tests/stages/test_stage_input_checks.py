# SPDX-License-Identifier: Apache-2.0
"""Input verification contracts for denoising and latent preparation stages."""

import pytest
import torch

from fastvideo.pipelines.basic.ltx2.stages.ltx2_latent_preparation import LTX2LatentPreparationStage
from fastvideo.pipelines.basic.wan.stages.causal_denoising import WanCausalDenoisingBase
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.latent_preparation import LatentPreparationStage
from fastvideo.pipelines.stages.matrixgame2_denoising import MatrixGame2CausalDenoisingStage
from fastvideo.pipelines.stages.matrixgame3_denoising import MatrixGame3DenoisingStage
from fastvideo.pipelines.stages.sr_denoising import SRDenoisingStage


@pytest.mark.parametrize("stage_cls, requires_timesteps", [
    (WanCausalDenoisingBase, False),
    (MatrixGame2CausalDenoisingStage, False),
    (MatrixGame3DenoisingStage, False),
    (DenoisingStage, True),
    (SRDenoisingStage, True),
])
def test_denoising_input_checks(stage_cls, requires_timesteps):
    stage = stage_cls.__new__(stage_cls)
    batch = ForwardBatch(
        data_type="video",
        generator=torch.Generator(),
        prompt_embeds=[torch.ones(1)],
        latents=torch.zeros(1, 2, 1, 2, 2),
        timesteps=torch.tensor([1]) if requires_timesteps else None,
    )
    prefix = ["timesteps"] if requires_timesteps else []
    result = stage.verify_input(batch, None)
    assert result.is_valid()
    assert list(result.to_dict()) == prefix + [
        "latents", "prompt_embeds", "image_embeds", "image_latent", "num_inference_steps", "guidance_scale",
        "eta", "generator", "do_classifier_free_guidance", "negative_prompt_embeds",
    ]

    batch.timesteps = None
    batch.latents = torch.zeros(1, 2, 2, 2)
    batch.prompt_embeds = []
    batch.do_classifier_free_guidance = True
    result = stage.verify_input(batch, None)
    assert not result.is_valid()
    assert result.get_failed_fields() == prefix + ["latents", "prompt_embeds", "negative_prompt_embeds"]
    assert str(result.get_detailed_failures()["negative_prompt_embeds"][0]) == "Validator '<lambda>' failed. Actual: []"


@pytest.mark.parametrize("stage_cls", [LatentPreparationStage, LTX2LatentPreparationStage])
def test_latent_preparation_input_checks(stage_cls):
    stage = stage_cls.__new__(stage_cls)
    batch = ForwardBatch(
        data_type="video", generator=torch.Generator(), prompt_embeds=[torch.ones(1)], height=16, width=16,
    )
    fields = ["num_videos_per_prompt", "generator", "num_frames", "height", "width", "latents"]
    result = stage.verify_input(batch, None)
    assert result.is_valid()
    assert list(result.to_dict()) == ["prompt_or_embeds", "prompt_embeds", *fields]

    batch.prompt_embeds = []
    result = stage.verify_input(batch, None)
    assert result.is_valid()
    assert list(result.to_dict()) == ["prompt_or_embeds", *fields]

    batch.prompt_embeds = "invalid"
    batch.num_frames, batch.height, batch.width = 0, -1, 0
    result = stage.verify_input(batch, None)
    assert not result.is_valid()
    assert result.get_failed_fields() == ["prompt_or_embeds", "prompt_embeds", "num_frames", "height", "width"]
