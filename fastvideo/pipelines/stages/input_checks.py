# SPDX-License-Identifier: Apache-2.0
"""Shared input checks for denoising and latent preparation stages."""

from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult


def verify_denoising_input(batch: ForwardBatch) -> VerificationResult:
    result = VerificationResult()
    result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)])
    return _add_denoising_checks(result, batch)


def verify_denoising_input_without_timesteps(batch: ForwardBatch) -> VerificationResult:
    return _add_denoising_checks(VerificationResult(), batch)


def _add_denoising_checks(result: VerificationResult, batch: ForwardBatch) -> VerificationResult:
    result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
    result.add_check("prompt_embeds", batch.prompt_embeds, V.list_not_empty)
    result.add_check("image_embeds", batch.image_embeds, V.is_list)
    result.add_check("image_latent", batch.image_latent, V.none_or_tensor_with_dims(5))
    result.add_check("num_inference_steps", batch.num_inference_steps, V.positive_int)
    result.add_check("guidance_scale", batch.guidance_scale, V.positive_float)
    result.add_check("eta", batch.eta, V.non_negative_float)
    result.add_check("generator", batch.generator, V.generator_or_list_generators)
    result.add_check("do_classifier_free_guidance", batch.do_classifier_free_guidance, V.bool_value)
    result.add_check("negative_prompt_embeds", batch.negative_prompt_embeds,
                     lambda x: not batch.do_classifier_free_guidance or V.list_not_empty(x))
    return result


def verify_latent_preparation_input(batch: ForwardBatch) -> VerificationResult:
    result = VerificationResult()
    result.add_check(
        "prompt_or_embeds",
        None,
        lambda _:
        (V.string_or_list_strings(batch.prompt) or not batch.prompt_embeds or V.list_not_empty(batch.prompt_embeds)),
    )
    if batch.prompt_embeds:
        result.add_check("prompt_embeds", batch.prompt_embeds, V.list_of_tensors)
    result.add_check("num_videos_per_prompt", batch.num_videos_per_prompt, V.positive_int)
    result.add_check("generator", batch.generator, V.generator_or_list_generators)
    result.add_check("num_frames", batch.num_frames, V.positive_int)
    result.add_check("height", batch.height, V.positive_int)
    result.add_check("width", batch.width, V.positive_int)
    result.add_check("latents", batch.latents, V.none_or_tensor)
    return result
