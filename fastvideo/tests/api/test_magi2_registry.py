# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview registry, preset and converter-key contracts (CPU only)."""

from __future__ import annotations

import argparse
import json

import pytest

from fastvideo.api.presets import get_preset
from fastvideo.configs.pipelines.magi2 import Magi2T2VConfig
from fastvideo.registry import get_default_preset, get_model_family, get_pipeline_config_cls_from_name


@pytest.mark.parametrize("dirname", ["MAGI-2-preview-FastVideo", "converted"])
def test_converted_repo_resolves_to_magi2_config(tmp_path, dirname):
    # Matched by the directory name or by model_index.json's _class_name.
    repo = tmp_path / dirname
    repo.mkdir()
    (repo / "model_index.json").write_text(json.dumps({"_class_name": "Magi2Pipeline", "_diffusers_version": "0.33.0"}))
    path = str(repo)
    assert get_pipeline_config_cls_from_name(path) is Magi2T2VConfig
    assert get_model_family(path) == "magi2"
    assert get_default_preset(path) == "magi2_preview_540p"


def test_magi2_preset_matches_release_540p():
    preset = get_preset("magi2_preview_540p", "magi2")
    defaults = preset.defaults
    # 512x896 preview grid, 10 s decoded at 12.5 fps, 100 steps, video CFG 5.
    assert (defaults["height"], defaults["width"]) == (512, 896)
    assert defaults["num_frames"] / defaults["fps"] == 10.0
    assert defaults["num_inference_steps"] == 100
    assert defaults["guidance_scale"] == 5.0


def test_magi2_i2v_preset_shares_540p_sampling():
    t2v = get_preset("magi2_preview_540p", "magi2")
    i2v = get_preset("magi2_preview_540p_i2v", "magi2")
    assert (t2v.workload_type, i2v.workload_type) == ("t2v", "i2v")
    assert i2v.defaults == t2v.defaults


def test_magi2_registers_t2v_and_i2v(tmp_path):
    from fastvideo.registry import WorkloadType, _get_config_info
    repo = tmp_path / "MAGI-2-preview-FastVideo"
    repo.mkdir()
    (repo / "model_index.json").write_text(json.dumps({"_class_name": "Magi2Pipeline", "_diffusers_version": "0.33.0"}))
    info = _get_config_info(str(repo))
    assert set(info.workload_types) == {WorkloadType.T2V, WorkloadType.I2V}


def test_magi2_pipeline_config_defaults():
    config = Magi2T2VConfig()
    arch = config.dit_config.arch_config
    assert (arch.num_layers, arch.hidden_size, arch.num_heads_q) == (40, 3072, 24)
    assert list(arch.moe_layers) == list(range(2, 38))
    assert config.audio_guidance_scale == 7.0
    assert config.text_encoder_skip_layers == 2
    assert config.text_encoder_configs[0].arch_config.output_hidden_states
    # The encoder encodes the image-to-video reference image.
    assert config.vae_config.load_encoder and config.vae_config.load_decoder
    assert (config.ref_image_type, config.ref_image_for_uncond) == ("original", True)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("decoder.layers.0.weight_v", "decoder.conv1.weight_v"),
        ("decoder.layers.1.layers.0.alpha", "decoder.block.0.snake1.alpha"),
        ("decoder.layers.1.layers.1.weight_g", "decoder.block.0.conv_t1.weight_g"),
        ("decoder.layers.3.layers.2.layers.3.bias", "decoder.block.2.res_unit1.conv2.bias"),
        ("decoder.layers.5.layers.4.layers.2.beta", "decoder.block.4.res_unit3.snake2.beta"),
        ("decoder.layers.6.alpha", "decoder.snake1.alpha"),
        ("decoder.layers.7.weight_v", "decoder.conv2.weight_v"),
        ("encoder.layers.1.layers.0.layers.1.weight_v", "encoder.block.0.res_unit1.conv1.weight_v"),
        ("encoder.layers.2.layers.3.alpha", "encoder.block.1.snake1.alpha"),
        ("encoder.layers.5.layers.4.bias", "encoder.block.4.conv1.bias"),
        ("bottleneck.foo", None),
    ],
)
def test_stable_audio_keys_map_to_oobleck(raw, expected):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "scripts" / "checkpoint_conversion" / "convert_magi2_to_fastvideo.py"
    spec = importlib.util.spec_from_file_location("convert_magi2_to_fastvideo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._oobleck_key(raw) == expected


def test_fractional_fps_passes_the_request_boundary():
    from fastvideo.api.parser import ConfigValidationError, parse_config
    from fastvideo.api.sampling_param import SamplingParam
    from fastvideo.api.schema import GenerationRequest
    from fastvideo.entrypoints.openai.protocol import VideoGenerationRequest

    def fps_of(value):
        return parse_config(GenerationRequest, {"prompt": "a fox", "sampling": {"fps": value}}).sampling.fps

    assert fps_of(12.5) == 12.5
    assert isinstance(fps_of(24), int)
    with pytest.raises(ConfigValidationError):
        fps_of("fast")

    assert isinstance(fps_of(24.0), int)

    parser = SamplingParam.add_cli_args(argparse.ArgumentParser())
    assert parser.parse_args(["--fps", "12.5"]).fps == 12.5
    assert isinstance(parser.parse_args(["--fps", "24"]).fps, int)

    params = VideoGenerationRequest(prompt="a fox", fps=12.5, seconds="10").resolve_video_params()
    assert (params.fps, params.num_frames) == (12.5, 125)
    for value in (24, 24.0, "24"):
        request = VideoGenerationRequest(prompt="a fox", fps=value, video_params={"fps": value})
        assert (request.fps, request.video_params.fps) == (24, 24)
        assert isinstance(request.fps, int) and isinstance(request.video_params.fps, int)
    with pytest.raises(ValueError):
        VideoGenerationRequest(prompt="a fox", fps=0.5)


def test_preset_sampling_param_converts_to_a_request():
    from fastvideo.api.compat import legacy_generate_call_to_request
    from fastvideo.api.sampling_param import SamplingParam

    sampling = SamplingParam()
    for name, value in get_preset("magi2_preview_540p", "magi2").defaults.items():
        setattr(sampling, name, value)
    request = legacy_generate_call_to_request("a fox", sampling)
    assert (request.sampling.num_frames, request.sampling.fps) == (125, 12.5)


@pytest.mark.parametrize("class_name, body, expected", [
    ("Magi2Pipeline", {}, (12.5, None)),
    ("Magi2Pipeline", {"seconds": "10"}, (12.5, 125)),
    ("Magi2Pipeline", {"fps": 24}, (24, None)),
    ("WanPipeline", {"seconds": "2"}, (24, 48)),
])
def test_openai_requests_default_to_the_magi2_frame_rate(tmp_path, class_name, body, expected):
    from types import SimpleNamespace

    from fastvideo.api.compat import explicit_request_updates
    from fastvideo.entrypoints.openai.protocol import VideoGenerationRequest
    from fastvideo.entrypoints.openai.request_adapter import build_generation_request

    repo = tmp_path / "converted"
    repo.mkdir()
    (repo / "model_index.json").write_text(json.dumps({"_class_name": class_name, "_diffusers_version": "0.33.0"}))
    request = build_generation_request("req-1", VideoGenerationRequest(prompt="a fox", **body),
                                       SimpleNamespace(model_path=str(repo), workload_type="t2v"),
                                       served_model_name=str(repo), output_dir=str(tmp_path))
    updates = explicit_request_updates(request)
    assert (updates["fps"], updates.get("num_frames")) == expected
