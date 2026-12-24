# SPDX-License-Identifier: Apache-2.0
"""CPU checks for MiniMax-H3-Image packing, the 2D VAE, PDD heads, and NVFP4 names."""

from __future__ import annotations

import json
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from fastvideo.configs.models.dits.minimax_h3 import (
    MiniMaxH3ArchConfig,
    MiniMaxH3Config,
    MiniMaxH3ImageArchConfig,
    MiniMaxH3ImageConfig,
)
from fastvideo.configs.models.vaes.minimax_h3_image import MiniMaxH3ImageVAEArchConfig, MiniMaxH3ImageVAEConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.layers.quantization.nvfp4_config import is_minimax_h3_nvfp4_linear_prefix
from fastvideo.models.dits.minimax_h3 import MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel
from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from fastvideo.models.vaes.minimax_h3_image import AutoencoderKLMiniMaxH3Image
from fastvideo.models.vaes.minimax_h3_video import AutoencoderKLMiniMaxH3, _split_spatial_tiles, _stitch_spatial_tiles
from fastvideo.pipelines.basic.minimax_h3_image import stages
from fastvideo.pipelines.basic.minimax_h3_image.minimax_h3_image_pipeline import MiniMaxH3ImageModularPipeline
from fastvideo.pipelines.basic.minimax_h3_image.packing import (
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    build_image_packed_sequence,
    edit_label,
    get_image_canvas_size,
    rounded_sample_sigmas,
)
from fastvideo.pipelines.lora_pipeline import LoRAModelLayers
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.platforms import AttentionBackendEnum
from fastvideo.registry import _is_minimax_h3_image, _is_minimax_h3_video, get_model_family


def _tiny_dit_arch(**overrides: object) -> MiniMaxH3ArchConfig:
    fields = dict(
        hidden_size=32,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        text_dim=16,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    )
    fields.update(overrides)
    return MiniMaxH3ArchConfig(**fields)


def test_canvas_scales_small_images_and_keeps_large_ones() -> None:
    assert get_image_canvas_size(1024, 1024, 2048 * 2048, 32) == (2048, 2048)
    assert get_image_canvas_size(4096, 4096, 2048 * 2048, 32) == (4096, 4096)
    height, width = get_image_canvas_size(100, 100, 2048 * 2048, 32)
    assert height % 32 == 0 and width % 32 == 0
    assert height * width >= 2048 * 2048


def test_edit_label_has_no_angle_brackets() -> None:
    assert edit_label(1) == "Picture 1: "
    assert "<" not in edit_label(2)


def test_packed_layout_puts_references_before_the_target() -> None:
    tags = torch.tensor([1, 1, 0, 1], dtype=torch.long)
    position_ids, token_tags, image_indices, text_indices, num_reference_rows = build_image_packed_sequence(
        tags,
        reference_grids=[(4, 4)],
        latent_height=4,
        latent_width=4,
        patch_size=(1, 2, 2),
    )
    assert num_reference_rows == 4
    assert text_indices.tolist() == [0, 1, 2, 3]
    assert image_indices[0].item() == 4
    assert token_tags[image_indices].eq(0).all()
    assert position_ids.dtype == torch.float64
    assert position_ids.shape == (4 + 4 + 4, 3)
    # Text occupies axis 0. Each image is one later rotary time slot.
    assert position_ids[:4, 1:].eq(0).all()
    assert position_ids[4:8, 0].eq(position_ids[4, 0]).all()
    assert position_ids[8:, 0].eq(position_ids[4, 0] + 1).all()


def test_sigma_round_trip_keeps_six_steps() -> None:
    sigmas = rounded_sample_sigmas()
    assert sigmas.shape == (len(MINIMAX_H3_IMAGE_SAMPLE_SIGMAS), )
    assert sigmas[-1].item() == 0.0
    assert torch.all(sigmas[1:] < sigmas[:-1])


def test_video_detector_does_not_claim_the_image_repo() -> None:
    assert get_model_family("MiniMaxAI/MiniMax-H3-Image") == "minimax_h3_image"
    assert get_model_family("MiniMaxAI/MiniMax-H3") == "minimax_h3"
    assert get_model_family("FastVideo/FastVideo-Minimax-FastH3-Preview-v0.2") == "minimax_h3"
    assert _is_minimax_h3_image("MiniMaxAI/MiniMax-H3-Image-PE") is False
    assert _is_minimax_h3_video("MiniMaxAI/MiniMax-H3") is True
    assert _is_minimax_h3_video("exports/minimax-h3-image") is False
    assert _is_minimax_h3_image("minimaxh3imagepipeline") is True
    assert _is_minimax_h3_video("minimaxh3modularpipeline") is True


def test_local_image_manifest_is_not_classified_as_video(tmp_path) -> None:
    model_dir = tmp_path / "custom-export"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text(
        json.dumps({
            "_class_name": "MiniMaxH3ImagePipeline",
            "_diffusers_version": "0.39.0",
        }),
        encoding="utf-8",
    )
    assert get_model_family(str(model_dir)) == "minimax_h3_image"


def test_image_dit_pdd_heads_replace_audio_and_proj_out(distributed_setup) -> None:
    del distributed_setup
    image = MiniMaxH3ImageTransformer2DModel(
        MiniMaxH3ImageConfig(arch_config=_tiny_image_arch(), prefix="minimax_h3"),
        {},
    )
    video = MiniMaxH3Transformer3DModel(MiniMaxH3Config(arch_config=_tiny_dit_arch(), prefix="minimax_h3"), {})
    assert image.audio_proj_in is None and image.audio_proj_out is None
    assert image.proj_out is None and image.pdd_proj_out is not None
    assert len(image.pdd_proj_out) == 2
    assert video.audio_proj_in is not None and video.proj_out is not None
    assert video.pdd_proj_out is None
    assert AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3 not in image.supported_attention_backends
    assert AttentionBackendEnum.ATTN_QAT_INFER in image.supported_attention_backends

    main_ffn = [
        name for name, _module in image.named_modules()
        if name.startswith("transformer_blocks.") and (name.endswith("ff.fc_in") or name.endswith("ff.fc_out"))
    ]
    assert main_ffn
    for name in main_ffn:
        assert is_minimax_h3_nvfp4_linear_prefix(f"minimax_h3.{name}")
    assert not is_minimax_h3_nvfp4_linear_prefix("minimax_h3.token_refiner.refiner_blocks.0.ff.fc_in")
    assert not is_minimax_h3_nvfp4_linear_prefix("minimax_h3.pdd_proj_out.0")
    assert not is_minimax_h3_nvfp4_linear_prefix("minimax_h3.proj_in")

    text = torch.randn(1, 2, 16)
    hidden = torch.randn(1, 4, 16)
    position_ids = torch.zeros(6, 3)
    position_ids[:2, 0] = torch.arange(2)
    tags = torch.tensor([1, 1, 0, 0, 0, 0])
    from fastvideo.forward_context import set_forward_context

    timestep_indices = torch.zeros(6, dtype=torch.long)
    forward_kwargs = dict(
        hidden_states=hidden,
        audio_hidden_states=hidden.new_empty(1, 0, 1),
        encoder_hidden_states=text,
        timestep=torch.tensor([0.5]),
        timestep_indices=timestep_indices,
        token_tags=tags,
        position_ids=position_ids,
        video_indices=torch.arange(2, 6),
        audio_indices=torch.empty(0, dtype=torch.long),
        text_indices=torch.arange(2),
    )
    with torch.inference_mode(), set_forward_context(current_timestep=0, attn_metadata=None):
        first, _audio = image(**forward_kwargs, pdd_step_index=0)
        second, _audio = image(**forward_kwargs, pdd_step_index=1)
    assert first.shape == (1, 4, 16)
    assert not torch.equal(first, second)


def _tiny_image_arch() -> MiniMaxH3ImageArchConfig:
    base = _tiny_dit_arch()
    values = {name: getattr(base, name) for name in base.__dataclass_fields__ if name != "_supported_attention_backends"}
    values["num_pdd_heads"] = 2
    values["audio_enabled"] = False
    return MiniMaxH3ImageArchConfig(**values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVFP4QuantizeMethod construction requires CUDA")
def test_image_ffn_still_selects_nvfp4_when_cuda_is_available(distributed_setup) -> None:
    from fastvideo.layers.linear import UnquantizedLinearMethod
    from fastvideo.layers.quantization.nvfp4_config import NVFP4Config, NVFP4QuantizeMethod

    model = MiniMaxH3ImageTransformer2DModel(
        MiniMaxH3ImageConfig(
            arch_config=_tiny_image_arch(),
            prefix="minimax_h3",
            quant_config=NVFP4Config(),
        ),
        {},
    )
    feed_forward = model.transformer_blocks[0].ff
    assert isinstance(feed_forward.fc_in.quant_method, NVFP4QuantizeMethod)
    assert isinstance(feed_forward.fc_out.quant_method, NVFP4QuantizeMethod)
    assert isinstance(model.pdd_proj_out[0].quant_method, UnquantizedLinearMethod)
    assert isinstance(model.proj_in.quant_method, UnquantizedLinearMethod)


def test_image_vae_requires_checkpoint_statistics() -> None:
    config = MiniMaxH3ImageVAEConfig()
    with torch.device("meta"), pytest.raises(ValueError, match="latents_mean and latents_std"):
        AutoencoderKLMiniMaxH3Image(config)
    with pytest.raises(ValueError, match="one entry per latent channel"):
        config.update_model_arch({"latents_mean": [0.0], "latents_std": [1.0]})
    with pytest.raises(ValueError, match="finite positive"):
        config.update_model_arch({"latent_channels": 1, "latents_mean": [0.0], "latents_std": [0.0]})


def _tiny_image_vae() -> AutoencoderKLMiniMaxH3Image:
    arch = MiniMaxH3ImageVAEArchConfig(
        latent_channels=4,
        block_out_channels=(32, ),
        spatial_downsample_factors=(2, ),
        temporal_downsample_factors=(1, ),
        layers_per_block=1,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=2,
        decoder_rope_dim_ratio=0.5,
    )
    config = MiniMaxH3ImageVAEConfig(arch_config=arch, use_tiling=True)
    config.update_model_arch({"latents_mean": [1.0, 2.0, 3.0, 4.0], "latents_std": [2.0] * 4})
    return AutoencoderKLMiniMaxH3Image(config)


def test_image_vae_encoder_decoder_shapes() -> None:
    vae = _tiny_image_vae()
    assert vae.normalize_latents(torch.zeros(1, 4, 1, 1)).flatten().tolist() == [-0.5, -1.0, -1.5, -2.0]
    pixels = torch.rand(1, 3, 32, 32)
    latents = vae.encode(vae.normalize_pixels(pixels)).latent_dist.mode()
    assert latents.shape == (1, 4, 16, 16)
    decoded = vae.decode(latents).sample
    assert decoded.shape == (1, 3, 32, 32)
    assert vae.post_quant_conv.__class__.__name__ == "Conv2d"
    assert isinstance(vae.encoder, torch.nn.Module)


def test_sequential_load_defaults_on_for_the_image_pipeline() -> None:
    pipeline = MiniMaxH3ImageModularPipeline.__new__(MiniMaxH3ImageModularPipeline)
    enabled = FastVideoArgs(
        model_path="MiniMaxAI/MiniMax-H3-Image",
        lazy_module_load=False,
        h3_sequential_load=None,
    )
    disabled = FastVideoArgs(
        model_path="MiniMaxAI/MiniMax-H3-Image",
        lazy_module_load=False,
        h3_sequential_load=False,
    )
    assert pipeline._defer_denoise_modules(enabled) is True
    assert pipeline._defer_denoise_modules(disabled) is False


@pytest.fixture
def image_snapshot(tmp_path) -> str:
    manifest = {
        "_class_name": "MiniMaxH3ImagePipeline",
        "_diffusers_version": "0.37.0",
        "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", {"subfolder": "text_encoder"}],
        "tokenizer": ["transformers", "Qwen2TokenizerFast"],
        "processor": ["transformers", "Qwen3VLProcessor"],
        "transformer": ["diffusers", "MiniMaxH3DiTModel"],
        "vae": ["diffusers", "MiniMaxH3ImageVAE"],
        "scheduler": None,
    }
    (tmp_path / "model_index.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name in ("text_encoder", "tokenizer", "processor", "transformer_diffusers", "vae_diffusers", "scheduler"):
        (tmp_path / name).mkdir()
    return str(tmp_path)


def test_image_from_pretrained_resolves_hub_revision(image_snapshot, monkeypatch, distributed_setup) -> None:
    model_id = "MiniMaxAI/MiniMax-H3-Image"
    download = Mock(return_value=image_snapshot)
    monkeypatch.setattr("fastvideo.utils.snapshot_download", download)
    modules = {name: torch.nn.Identity() for name in MiniMaxH3ImageModularPipeline._required_config_modules}
    pipeline = MiniMaxH3ImageModularPipeline.from_pretrained(
        model_id, workload_type="t2i", revision="test-revision", tp_size=1, sp_size=1, loaded_modules=modules)

    download.assert_called_once()
    assert download.call_args.kwargs["repo_id"] == model_id
    assert download.call_args.kwargs["revision"] == "test-revision"
    patterns = download.call_args.kwargs["allow_patterns"]
    assert "transformer_diffusers/**" in patterns and "vae_diffusers/**" in patterns
    assert "transformer/**" not in patterns and "vae/**" not in patterns
    assert pipeline.model_path == image_snapshot
    assert pipeline.get_module("scheduler") is modules["scheduler"]
    assert pipeline.get_module("text_encoder") is modules["text_encoder"]
    pipeline._load_config(pipeline.model_path)
    download.assert_called_once()


def test_image_pipeline_generation_and_reference_edit(image_snapshot, distributed_setup, monkeypatch) -> None:
    """Run the six image heads and 2D decoder with synthetic weights and a stand-in for Qwen3-VL."""
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: torch.device("cpu"))
    for name in ("REFERENCE_MIN_SHORT_EDGE", "VISION_MIN_SHORT_EDGE", "VISION_MAX_SHORT_EDGE"):
        monkeypatch.setattr(stages, name, 32)

    class Conditioner(torch.nn.Module):
        dtype = torch.float32

        def forward(self, input_ids, **kwargs):
            return torch.zeros(input_ids.numel(), 16)

    tokenizer = Mock(return_value={"input_ids": [1, 2]})
    tokenizer.convert_tokens_to_ids.return_value = 3
    processor = Mock(merge_size=2, return_value={
        "pixel_values": torch.zeros(1, 3, 32, 32),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    })
    arch = _tiny_image_arch()
    arch.num_pdd_heads = 6
    dit = MiniMaxH3ImageTransformer2DModel(MiniMaxH3ImageConfig(arch_config=arch, prefix="minimax_h3"), {})
    # ReplicatedLinear allocates empty weights for checkpoint loading.
    for param in dit.parameters():
        torch.nn.init.normal_(param, std=0.02)
    head_calls = []
    for index, head in enumerate(dit.pdd_proj_out):
        head.register_forward_hook(lambda _module, _args, _out, i=index: head_calls.append(i))

    pipeline = MiniMaxH3ImageModularPipeline.from_pretrained(
        image_snapshot,
        workload_type="t2i",
        tp_size=1,
        sp_size=1,
        min_generation_area=1024,
        h3_sequential_load=False,
        lazy_module_load=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        text_encoder_cpu_offload=False,
        vae_cpu_offload=False,
        use_fsdp_inference=False,
        loaded_modules={
            "text_encoder": Conditioner(),
            "tokenizer": tokenizer,
            "processor": SimpleNamespace(image_processor=processor),
            "transformer": dit.eval(),
            "vae": _tiny_image_vae().eval(),
            "scheduler": MiniMaxH3Scheduler(),
        },
    )
    assert pipeline.fastvideo_args.pipeline_config.min_generation_area == 1024
    outputs = []
    for reference in (None, Image.new("RGB", (32, 32))):
        head_calls.clear()
        batch = ForwardBatch(data_type="image", prompt="test", height=32, width=32, num_frames=1, seed=0,
                             num_inference_steps=6, guidance_scale=1.0, pil_image=reference)
        output = pipeline.forward(batch, pipeline.fastvideo_args).output
        assert head_calls == list(range(6))
        assert output.shape == (1, 3, 1, 32, 32) and output.dtype == torch.uint8
        assert output.min() < output.max()
        assert processor.called == (reference is not None)
        outputs.append(output)
    assert not torch.equal(*outputs)


def test_diffusers_folders_still_dispatch_to_canonical_loaders() -> None:
    pipeline = MiniMaxH3ImageModularPipeline.__new__(MiniMaxH3ImageModularPipeline)
    pipeline.model_path = "/models/custom-export"
    transformer_name, transformer_path = pipeline._component_load_target("transformer")
    vae_name, vae_path = pipeline._component_load_target("vae")
    assert transformer_name == "transformer"
    assert transformer_path == "/models/custom-export/transformer_diffusers"
    assert vae_name == "vae"
    assert vae_path == "/models/custom-export/vae_diffusers"


def test_reloading_the_text_encoder_drops_the_denoise_modules() -> None:
    pipeline = MiniMaxH3ImageModularPipeline.__new__(MiniMaxH3ImageModularPipeline)
    transformer = torch.nn.Linear(1, 1)
    vae = torch.nn.Linear(1, 1)
    stage = SimpleNamespace(vae=vae, transformer=transformer, scheduler=object())
    pipeline._stage_name_mapping = {"sampling_stage": stage}
    pipeline._sampling_stage_ready = True
    pipeline.modules = {"transformer": transformer, "vae": vae, "text_encoder": object()}
    pipeline.trainable_transformer_modules = {"transformer": transformer}
    pipeline.lora_layers = {"transformer": LoRAModelLayers([("transformer_blocks.0", transformer)])}
    transformer_ref = weakref.ref(transformer)
    del transformer
    pipeline._release_denoise_modules()
    assert transformer_ref() is None
    assert not pipeline.lora_layers
    assert "transformer" not in pipeline.modules
    assert "vae" not in pipeline.modules
    assert "text_encoder" in pipeline.modules
    assert stage.transformer is None
    assert stage.vae is None
    assert pipeline._sampling_stage_ready is False


def test_image_tiling_uses_the_video_spatial_helpers() -> None:
    assert not hasattr(AutoencoderKLMiniMaxH3Image, "_split_tiles")
    video = AutoencoderKLMiniMaxH3.__new__(AutoencoderKLMiniMaxH3)
    video.spatial_compression_ratio = 16
    assert video._split_tiles(400, 256, 64) == _split_spatial_tiles(400, 256, 64, 16)
    left = torch.arange(8, dtype=torch.float32).view(1, 1, 2, 4)
    right = torch.arange(8, 16, dtype=torch.float32).view(1, 1, 2, 4)
    shared = _stitch_spatial_tiles([[left, right]], [], [2])
    assert shared.shape[-1] == 6
    assert torch.equal(video._stitch_tiles([[left, right]], [], [2]), shared)


def test_image_pdd_heads_are_separate_fp32_fsdp_groups(distributed_setup) -> None:
    del distributed_setup
    from fastvideo.models.loader.fsdp_load import _mixed_precision_module_groups

    image = MiniMaxH3ImageTransformer2DModel(
        MiniMaxH3ImageConfig(arch_config=_tiny_image_arch(), prefix="minimax_h3"),
        {},
    )
    video = MiniMaxH3Transformer3DModel(MiniMaxH3Config(arch_config=_tiny_dit_arch(), prefix="minimax_h3"), {})
    image_groups, _image_ignored = _mixed_precision_module_groups(image, torch.bfloat16)
    video_groups, _video_ignored = _mixed_precision_module_groups(video, torch.bfloat16)
    image_names = [name for name, _module in image_groups]
    video_by_name = dict(video_groups)
    assert "pdd_proj_out" not in image_names
    assert "pdd_proj_out.0" in image_names and "pdd_proj_out.1" in image_names
    assert all(not isinstance(module, torch.nn.ModuleList) for _name, module in image_groups)
    assert video_by_name["proj_out"] is video.proj_out
    assert video_by_name["time_embedder"] is video.time_embedder
    for name, _parameter in image.named_parameters():
        if name.startswith("pdd_proj_out."):
            assert image._get_parameter_dtype(name, torch.bfloat16) == torch.float32


@pytest.mark.parametrize("layerwise", [True, False])
def test_image_conditioning_respects_encoder_placement(monkeypatch, layerwise) -> None:
    device = torch.device("cpu")
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: device)
    moves = []
    encoder = SimpleNamespace(parameters=lambda: iter([torch.empty(1)]), to=moves.append)
    if layerwise:
        encoder._h3_encoder_layerwise_device = device
    stage = stages.MiniMaxH3ImageConditioningStage(encoder, object(), None)
    monkeypatch.setattr(stage, "_encode", lambda *_: (torch.zeros(1, 2, 16), torch.ones(2, dtype=torch.long)))
    batch = ForwardBatch(data_type="image", prompt="test")
    stage.forward(batch, SimpleNamespace(text_encoder_cpu_offload=True))
    assert moves == ([] if layerwise else [device, "cpu"])
    assert batch.prompt_embeds[0].shape == (1, 2, 16)


@pytest.mark.parametrize("fsdp,layerwise", [(True, False), (False, True), (False, False)])
def test_image_sampling_uses_compute_device_and_offloads_before_decode(monkeypatch, fsdp, layerwise) -> None:
    device = torch.device("cpu")
    monkeypatch.setattr(stages, "get_local_torch_device", lambda: device)
    events = []

    class OffloadedDiT(torch.nn.Module):
        patch_size = (1, 2, 2)

        def __init__(self):
            super().__init__()
            # Simulate offloaded storage distinct from the compute device on CPU-only runners.
            self.weight = torch.nn.Parameter(torch.empty(1, device="meta"))

        def to(self, target):
            events.append(target)

        def forward(self, **kwargs):
            assert all(t.device == device for t in kwargs.values() if isinstance(t, torch.Tensor))
            events.append(kwargs["pdd_step_index"])
            return torch.zeros_like(kwargs["hidden_states"]), None

    def decode(latents, return_dict):
        events.append("decode")
        return (latents.new_zeros(1, 3, 32, 32), )

    vae = SimpleNamespace(spatial_compression_ratio=16, latent_channels=4, decode=decode,
                          denormalize_latents=lambda x: x, denormalize_pixels=lambda x: x)
    stage = stages.MiniMaxH3ImageSamplingStage(vae, OffloadedDiT(), MiniMaxH3Scheduler(), 1024)
    args = SimpleNamespace(dit_cpu_offload=True, dit_layerwise_offload=layerwise, use_fsdp_inference=fsdp,
                           vae_cpu_offload=False)
    batch = ForwardBatch(data_type="image", prompt="test", height=32, width=32, num_frames=1,
                         num_inference_steps=6, guidance_scale=1.0)
    stages.MiniMaxH3ImageInputStage(1024).forward(batch, args)
    batch.prompt_embeds = [torch.zeros(1, 2, 16)]
    batch.extra[stages.TEXT_TOKEN_TAGS_KEY] = torch.ones(2, dtype=torch.long)
    stage.forward(batch, args)
    steps = list(range(6))
    assert events == (steps + ["decode"] if fsdp or layerwise else ["cpu", device, *steps, "cpu", "decode"])
    assert batch.output.shape == (1, 3, 1, 32, 32)
