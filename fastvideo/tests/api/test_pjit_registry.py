# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from fastvideo.api.compat import generator_config_to_fastvideo_args, normalize_generation_request, request_to_sampling_param
from fastvideo.api.sampling_param import SamplingParam
from fastvideo.api.schema import GenerationRequest, SamplingConfig
from fastvideo.configs.pipelines.pjit import PJiTPipelineConfig
from fastvideo.fastvideo_args import WorkloadType
from fastvideo.registry import get_model_info, get_preset_selection


@pytest.mark.parametrize("local_copy", [True, False])
def test_pjit_registry_and_sampling_defaults(tmp_path, local_copy):
    path = "Linum-AI/pjit-21k"
    if local_copy:
        (tmp_path / "config.json").write_text(json.dumps({"model": "P-JiT 21K"}))
        (tmp_path / "model.safetensors").touch()
        path = str(tmp_path)

    info = get_model_info(path, workload_type=WorkloadType.T2I)
    assert info.pipeline_cls.__name__ == "PJiTPipeline"
    assert info.pipeline_config_cls is PJiTPipelineConfig
    assert get_preset_selection(path) == ("pjit_21k", "pjit")
    params = SamplingParam.from_pretrained(path)
    assert (params.num_frames, params.height, params.width) == (1, 1024, 1024)
    assert (params.num_inference_steps, params.guidance_scale, params.negative_prompt) == (50, 15.0, "")


def test_default_generator_exports_one_image():
    model_id = "Linum-AI/pjit-21k"
    args = generator_config_to_fastvideo_args({"model_path": model_id})
    assert args.workload_type == WorkloadType.T2I
    request = normalize_generation_request({"prompt": "A red teapot", "sampling": {"seed": 2}})
    params = request_to_sampling_param(request, model_path=model_id)
    assert (params.num_frames, params.guidance_scale, params.negative_prompt, params.seed) == (1, 15.0, "", 2)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pipeline": {"workload_type": "t2v"}}, "workload_type='t2i'"),
        ({"engine": {"num_gpus": 2}}, "single-device"),
        ({"engine": {"use_fsdp_inference": True}}, "FSDP disabled"),
        ({"engine": {"disable_autocast": True}}, "requires BF16 autocast"),
        ({"engine": {"quantization": {"transformer_quant": "NVFP4"}}}, "transformer quantization"),
        ({"pipeline": {"components": {"lora_path": "adapter"}}}, "LoRA adapter"),
        ({"pipeline": {"components": {"transformer_weights": "replacement.safetensors"}}}, "checkpoint directory"),
        ({"pipeline": {"components": {"override_transformer_cls_name": "OtherDiT"}}}, "PyramidJiT transformer class"),
        ({"pipeline": {"experimental": {"output_type": "latent"}}}, "Latent output"),
        ({"pipeline": {"experimental": {"noise_scale": float("nan")}}}, "noise_scale must be a finite number"),
        ({"pipeline": {"experimental": {"apg_rescale": float("inf")}}}, "apg_rescale must be a finite number"),
    ],
)
def test_unsupported_options_fail_during_generator_config_resolution(overrides, message):
    with pytest.raises(ValueError, match=message):
        generator_config_to_fastvideo_args({"model_path": "Linum-AI/pjit-21k", **overrides})


@pytest.mark.parametrize("field,value", [("audio_path", "speech.wav"), ("action_path", "actions.json"),
                                         ("pose_video_path", "pose.mp4")])
def test_pjit_rejects_unsupported_conditioning(field, value):
    model_id = "Linum-AI/pjit-21k"
    request = normalize_generation_request({"prompt": "a teapot", "inputs": {field: value}})
    params = request_to_sampling_param(request, model_path=model_id)
    with pytest.raises(ValueError, match=rf"request\.inputs\.{field}"):
        PJiTPipelineConfig().apply_request_constraints(request, params)


@pytest.mark.parametrize("count", [-2, 1.5, True])
def test_pjit_rejects_invalid_image_count_before_dispatch(count):
    request = normalize_generation_request(
        GenerationRequest(prompt="a teapot", sampling=SamplingConfig(num_videos_per_prompt=count)))
    params = request_to_sampling_param(request, model_path="Linum-AI/pjit-21k")
    with pytest.raises(ValueError, match="num_videos_per_prompt must be a positive integer"):
        PJiTPipelineConfig().apply_request_constraints(request, params)
