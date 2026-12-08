# SPDX-License-Identifier: Apache-2.0
"""PAN 2 and FastPAN2 over the OpenAI-compatible routes: one served instance for text-to-video and first-frame
image-to-video, geometry admission, ``/v1/model_info`` capabilities and guardrail rejections. No GPU is needed."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from fastvideo.api.parser import parse_config
from fastvideo.api.schema import ServeConfig
from fastvideo.entrypoints.openai.generation_capabilities import video_output_capabilities
from fastvideo.entrypoints.openai.protocol import VideoGenerationRequest
from fastvideo.entrypoints.openai.request_adapter import RequestAdaptationError, build_generation_request
from fastvideo.pipelines.basic.pan2.geometry import pan2_num_frames
from fastvideo.pipelines.basic.pan2.guardrails import (
    GUARDRAIL_VIOLATION_MARKER,
    PAN2GuardrailViolationError,
    is_guardrail_violation,
)

ROOT = Path(__file__).resolve().parents[3]
SERVE_FILES = {"openai_pan2.yaml": "IFM/PAN2", "openai_fastpan2.yaml": "IFM/FastPAN2"}


def _config(name: str) -> ServeConfig:
    return parse_config(ServeConfig, yaml.safe_load((ROOT / "examples" / "serving" / name).read_text()))


def _args(config: ServeConfig) -> SimpleNamespace:
    # The shipped serve files declare workload_type t2v; image-to-video must work on that same instance.
    return SimpleNamespace(model_path=config.generator.model_path, lora_path=None, lora_nickname="default",
                           lora_strength=1.0, override_pipeline_cls_name=None,
                           workload_type=SimpleNamespace(value=config.generator.pipeline.workload_type))


def _adapt(tmp_path: Path, name: str, **fields):
    config = _config(name)
    request = VideoGenerationRequest(prompt='{"video_style": "a red fox"}', **fields)
    return build_generation_request("pan2_request", request, _args(config),
                                    served_model_name=config.server.served_model_name or "",
                                    output_dir=str(tmp_path), default_request=config.default_request)


def _image(tmp_path: Path) -> str:
    path = tmp_path / "frame.png"
    Image.new("RGB", (64, 36)).save(path)
    return str(path)


@pytest.mark.parametrize(("name", "model_path"), SERVE_FILES.items())
def test_serve_file_serves_the_model_for_both_tasks_from_one_instance(name, model_path):
    config = _config(name)
    assert config.generator.model_path == model_path
    assert config.generator.pipeline.workload_type == "t2v"
    assert config.default_request.sampling.fps == 24


def test_serve_defaults_match_each_checkpoint():
    base = _config("openai_pan2.yaml").default_request.sampling
    student = _config("openai_fastpan2.yaml").default_request.sampling
    assert (base.height, base.width, base.num_frames) == (704, 1248, 313)
    assert (base.num_inference_steps, base.guidance_scale) == (50, 2.5)
    assert (student.height, student.width, student.num_frames) == (704, 1248, 121)
    assert (student.num_inference_steps, student.guidance_scale) == (8, 1.0)


@pytest.mark.parametrize("name", SERVE_FILES)
def test_text_only_request_is_text_to_video_and_keeps_the_caption_verbatim(tmp_path, name):
    adapted = _adapt(tmp_path, name)
    assert adapted.inputs.image_path is None
    assert adapted.prompt == '{"video_style": "a red fox"}'


@pytest.mark.parametrize("name", SERVE_FILES)
@pytest.mark.parametrize("field", ["image_reference", "input_reference", "reference_url"])
def test_first_frame_reference_is_image_to_video(tmp_path, name, field):
    frame = _image(tmp_path)
    value = {"image_url": frame} if field == "image_reference" else frame
    adapted = _adapt(tmp_path, name, **{field: value})
    assert adapted.inputs.image_path == frame
    assert adapted.output.output_path.endswith(".mp4")


@pytest.mark.parametrize("name", SERVE_FILES)
def test_request_geometry_overrides_the_served_defaults(tmp_path, name):
    adapted = _adapt(tmp_path, name, width=1248, height=704, num_frames=241, seed=7)
    assert (adapted.sampling.width, adapted.sampling.height, adapted.sampling.num_frames) == (1248, 704, 241)
    assert adapted.sampling.seed == 7


@pytest.mark.parametrize(("seconds", "frames"), [(5, 121), (10, 241), (20, 481)])
def test_seconds_land_on_the_vae_frame_grid(tmp_path, seconds, frames):
    assert _adapt(tmp_path, "openai_pan2.yaml", seconds=seconds).sampling.num_frames == frames
    assert pan2_num_frames(seconds) == frames


@pytest.mark.parametrize(("fields", "message"), [
    ({"num_frames": 120}, "num_frames - 1 must be a multiple of 4"),
    ({"width": 1000}, "width must be a multiple of 32"),
    ({"height": 700}, "height must be a multiple of 32"),
    ({"task": "i2v"}, "only defined for MiniMax-H3"),
])
def test_unsupported_geometry_and_task_are_a_400_at_admission(tmp_path, fields, message):
    with pytest.raises(RequestAdaptationError, match=message):
        _adapt(tmp_path, "openai_fastpan2.yaml", **fields)


@pytest.mark.parametrize("extra", [
    {"image_reference": [{"image_url": "a.png"}, {"image_url": "b.png"}]},
    {"video_reference": {"video_url": "clip.mp4"}},
    {"audio_reference": {"audio_url": "clip.wav"}},
])
def test_only_one_first_frame_is_accepted(tmp_path, extra):
    with pytest.raises(RequestAdaptationError, match="at most one image reference"):
        _adapt(tmp_path, "openai_pan2.yaml", **extra)


def test_capabilities_describe_the_shared_pan2_geometry():
    result = video_output_capabilities(SimpleNamespace(model_path="IFM/PAN2"))
    assert result == video_output_capabilities(SimpleNamespace(model_path="IFM/FastPAN2"))
    assert result["schema_version"] == 1
    assert result["fps"] == 24
    assert result["duration_seconds"] == {"min": 5, "max": 20}
    assert result["num_frames_by_duration_seconds"] == {str(s): 24 * s + 1 for s in range(5, 21)}
    assert result["recommended_frame_sizes"] == {"16:9": {"704p": [1248, 704]}}
    assert result["canvas_multiple"] == 32
    assert "tasks" not in result
    assert result["hardware_capacity_verified"] is False


def test_capabilities_resolve_a_local_checkpoint_from_its_manifest(tmp_path):
    checkpoint = tmp_path / "renamed-checkpoint"
    checkpoint.mkdir()
    (checkpoint / "modular_model_index.json").write_text(
        '{"_class_name": "PAN2ModularPipeline", "_diffusers_version": "0.41.0.dev0"}')
    assert video_output_capabilities(SimpleNamespace(model_path=str(checkpoint)))["fps"] == 24


def test_model_info_publishes_pan2_capabilities(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fastvideo.entrypoints.openai import common_api

    monkeypatch.setattr(common_api, "get_server_args",
                        lambda: SimpleNamespace(model_path="IFM/FastPAN2", lora_path=None))
    monkeypatch.setattr(common_api, "get_serving_engine",
                        lambda: SimpleNamespace(lora_runtime=None, model_manager=None))
    monkeypatch.setattr(common_api, "get_served_model_name", lambda: "fastpan2")
    app = FastAPI()
    app.include_router(common_api.router)
    with TestClient(app) as client:
        body = client.get("/v1/model_info").json()
    assert body["served_model_name"] == "fastpan2"
    assert body["video_output_capabilities"]["recommended_frame_sizes"]["16:9"]["704p"] == [1248, 704]


def test_guardrail_violation_is_recognized_as_an_exception_and_as_worker_text():
    violation = PAN2GuardrailViolationError(f"The prompt was {GUARDRAIL_VIOLATION_MARKER}.")
    assert is_guardrail_violation(violation)
    assert is_guardrail_violation(RuntimeError(f"RPC 'execute_forward' failed: worker 0: {violation}"))
    assert not is_guardrail_violation(RuntimeError("CUDA out of memory"))


@pytest.mark.parametrize(("error", "status"), [
    (PAN2GuardrailViolationError(f"The prompt was {GUARDRAIL_VIOLATION_MARKER}."), 400),
    (RuntimeError("CUDA out of memory"), 500),
])
def test_sync_route_reports_a_guardrail_rejection_as_a_client_error(monkeypatch, tmp_path, error, status):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fastvideo.entrypoints.openai import video_api

    class Engine:
        model_manager = None
        lora_runtime = None

        def validate_video_request(self, request):
            return None

        async def generate(self, request, **_kwargs):
            raise error

    config = _config("openai_fastpan2.yaml")
    for name, value in {
            "get_serving_engine": lambda: Engine(),
            "get_server_args": lambda: _args(config),
            "get_served_model_name": lambda: "fastpan2",
            "get_output_dir": lambda: str(tmp_path),
            "get_default_request": lambda: config.default_request,
            "get_media_reference_max_bytes": lambda: 1 << 20,
    }.items():
        monkeypatch.setattr(video_api, name, value)
    app = FastAPI()
    app.include_router(video_api.router)
    with TestClient(app) as client:
        response = client.post("/v1/videos/sync", json={"model": "fastpan2", "prompt": "{}"})
    assert response.status_code == status
    assert str(error) in response.json()["detail"]
