# SPDX-License-Identifier: Apache-2.0
"""Offline resolution of both official MOSS-Image checkpoints."""

import pytest

from fastvideo.fastvideo_args import WorkloadType
from fastvideo.registry import get_default_preset, get_model_family, get_model_info, get_registered_model_paths


@pytest.mark.parametrize("variant", ["SFT", "Base"])
def test_moss_image_registry(variant):
    model_id = f"OpenMOSS-Team/MOSS-Image-{variant}"
    assert model_id in get_registered_model_paths()
    assert get_model_family(model_id) == "moss_image"
    assert get_default_preset(model_id) == "moss_image"
    info = get_model_info(model_id, workload_type=WorkloadType.T2I)
    assert info.pipeline_cls.__name__ == "MossImagePipeline"
    assert info.pipeline_config_cls.__name__ == "MossImagePipelineConfig"


def test_preset_and_canvases():
    from fastvideo.api.compat import normalize_generation_request, request_to_sampling_param
    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
    from fastvideo.pipelines.basic.moss_image.presets import CANVASES

    config = MossImagePipelineConfig()
    config.check_pipeline_config()
    assert config.dit_precision == "bf16" and config.text_encoder_precisions == ("bf16",)
    assert config.vae_precision == "fp32" and config.scheduler_step_in_fp32
    assert (config.flow_shift, config.max_seq_len, config.slg_layers, config.slg_start_step) == (5., 4096, (22,), 0)
    assert CANVASES == {
        "1:1": (1024, 1024), "3:4": (880, 1184), "4:3": (1184, 880),
        "16:9": (1360, 768), "9:16": (768, 1360),
    }
    for variant in ("SFT", "Base"):
        request = normalize_generation_request({"prompt": "A kingfisher"})
        params = request_to_sampling_param(request, model_path=f"OpenMOSS-Team/MOSS-Image-{variant}")
        assert (params.width, params.height, params.num_frames) == (1024, 1024, 1)
        assert (params.num_inference_steps, params.guidance_scale, params.max_sequence_length) == (50, 3., 4096)
        assert params.negative_prompt == ""


def test_native_components(monkeypatch):
    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
    from fastvideo.models.registry import ModelRegistry
    from fastvideo.pipelines.basic.moss_image.moss_image_pipeline import MossImagePipeline
    from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase

    manifest = {
        "_class_name": "MOSSImagePipeline",
        "transformer": ["pipeline_moss_image", "MOSSImageTransformer"],
        "scheduler": ["pipeline_moss_image", "MOSSImageScheduler"],
        "text_encoder": ["transformers", "Qwen3_5Model"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }
    monkeypatch.setattr(ComposedPipelineBase, "_load_config", lambda self, path: manifest)
    resolved = object.__new__(MossImagePipeline)._load_config("local")
    for name in ("transformer", "scheduler", "vae"):
        library, arch = resolved[name]
        assert library == "diffusers"
        assert ModelRegistry.resolve_model_cls(arch)[0].__name__ == arch

    text, = MossImagePipelineConfig().text_encoder_configs
    text.update_model_arch({
        "architectures": ["Qwen3_5Model"],
        "text_config": {"rope_parameters": {"rope_theta": 10_000_000}, "max_position_embeddings": 262144},
    })
    assert text.architectures == ["Qwen3_5TextModel"]
    assert ModelRegistry.resolve_model_cls(text.architectures)[0].__name__ == "Qwen3_5TextModel"
    assert text.arch_config.resolved_rope_parameters()["rope_theta"] == 10_000_000
    assert text.max_position_embeddings == 262144


def test_renamed_local_checkpoint(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "model_index.json").write_text('{"_class_name": "MOSSImagePipeline", "_diffusers_version": "0.38.0"}')
    assert get_default_preset(str(root)) == "moss_image"
    info = get_model_info(str(root), workload_type=WorkloadType.T2I)
    assert info.pipeline_cls.__name__ == "MossImagePipeline"


def test_text_encoding_copies_output_tensor():
    from types import SimpleNamespace

    import torch

    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
    from fastvideo.pipelines.basic.moss_image.stages import MossImageTextEncodingStage

    class _Tokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            return messages[0]["content"]

        def __call__(self, text, **_kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    shared_buf = torch.full((1, 3, 4), 1.0, dtype=torch.float32)

    class _Encoder:
        def __init__(self):
            self.weight = torch.zeros(1, dtype=torch.float32)
            self.calls = 0

        def parameters(self):
            return iter((self.weight,))

        def __call__(self, input_ids, output_hidden_states=False):
            self.calls += 1
            shared_buf.fill_(float(self.calls))
            return SimpleNamespace(last_hidden_state=shared_buf)

    stage = MossImageTextEncodingStage(text_encoders=[_Encoder()], tokenizers=[_Tokenizer()])
    args = SimpleNamespace(pipeline_config=MossImagePipelineConfig(), text_encoder_cpu_offload=False)
    pos = stage.encode_text("pos", args, device="cpu", dtype=torch.float32)[0]
    neg = stage.encode_text("neg", args, device="cpu", dtype=torch.float32)[0]
    assert pos.data_ptr() != shared_buf.data_ptr()
    assert neg.data_ptr() != shared_buf.data_ptr()
    assert torch.equal(pos, torch.full_like(pos, 1.0))
    assert torch.equal(neg, torch.full_like(neg, 2.0))


def test_default_generator_config_preserves_moss_disable_autocast(tmp_path):
    from fastvideo.api.compat import generator_config_to_fastvideo_args
    from fastvideo.api.schema import EngineConfig, GeneratorConfig
    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig

    root = tmp_path / "moss"
    root.mkdir()
    (root / "model_index.json").write_text('{"_class_name": "MOSSImagePipeline", "_diffusers_version": "0.38.0"}')
    engine = EngineConfig()
    assert engine.disable_autocast is False
    config = GeneratorConfig(model_path=str(root), engine=engine)
    args = generator_config_to_fastvideo_args(config)
    assert isinstance(args.pipeline_config, MossImagePipelineConfig)
    assert args.pipeline_config.disable_autocast is True
    assert args.disable_autocast is True
