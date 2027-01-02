# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for component policies at the checkpoint and VAE boundaries."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.configs.pipelines.cosmos2_5 import Cosmos25Config, Cosmos25_14BConfig
from fastvideo.configs.pipelines.gen3c import Gen3CConfig, Gen3CInferenceConfig
from fastvideo.configs.pipelines.lingbot_video import LingBotVideoT2VConfig
from fastvideo.distributed import h3_encoder_split
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.minimax_h3 import MiniMaxH3Transformer3DModel
from fastvideo.models.loader import component_loader, fsdp_load
from fastvideo.models.vaes import cosmos25wanvae, gen3c_tokenizer_vae
from fastvideo.pipelines.stages import decoding


def test_declared_capability_flags_on_production_classes():
    assert PipelineConfig.vae_decode_reciprocal_std_fp32 is False
    assert PipelineConfig.vae_decode_channels_last_3d is False
    assert PipelineConfig.prefer_tokenizer_vae is False
    assert PipelineConfig.load_wan_vae_from_tokenizer_safetensors is False
    assert LingBotVideoT2VConfig.vae_decode_reciprocal_std_fp32 is True
    assert LingBotVideoT2VConfig.vae_decode_channels_last_3d is True
    assert Gen3CConfig.prefer_tokenizer_vae is True
    assert Gen3CInferenceConfig.prefer_tokenizer_vae is True
    assert Cosmos25Config.load_wan_vae_from_tokenizer_safetensors is True
    assert Cosmos25_14BConfig.load_wan_vae_from_tokenizer_safetensors is False
    assert BaseDiT.supports_prequantized_fp8 is False
    assert BaseDiT.load_on_cpu_for_layerwise_offload is False
    assert MiniMaxH3Transformer3DModel.supports_prequantized_fp8 is True
    assert MiniMaxH3Transformer3DModel.load_on_cpu_for_layerwise_offload is True


class LingBotVideoLookalikeConfig(PipelineConfig):
    pass


class Gen3CLookalikeConfig(PipelineConfig):
    pass


class Cosmos25LookalikeConfig(PipelineConfig):
    pass


class MiniMaxH3LayerwiseLookalike(BaseDiT):
    param_names_mapping = {}
    reverse_param_names_mapping = {}
    hidden_size = 1

    def forward(self, *args, **kwargs):
        return None


@pytest.mark.parametrize("config,reciprocal,channels_last", [
    (PipelineConfig(vae_tiling=False), False, False),
    (LingBotVideoT2VConfig(), True, True),
    (LingBotVideoLookalikeConfig(vae_tiling=False), False, False),
    (SimpleNamespace(), False, False),
    (Mock(), False, False),
    (SimpleNamespace(vae_decode_reciprocal_std_fp32=True), True, False),
    (SimpleNamespace(vae_decode_channels_last_3d=True), False, True),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vae_decode_boundary(monkeypatch, config, reciprocal, channels_last, dtype):
    monkeypatch.setattr(decoding, "get_local_torch_device", lambda: torch.device("cpu"))
    config.vae_precision, config.vae_decode_precision, config.vae_tiling = "fp32", None, False
    args = SimpleNamespace(pipeline_config=config, disable_autocast=True)
    vae = torch.nn.Module()
    vae.config = SimpleNamespace(latents_mean=(-0.7571,), latents_std=(2.8184,))
    vae.decode = Mock(side_effect=lambda value: value)
    stage = decoding.DecodingStage(vae)
    latents = torch.full((1, 2, 2, 2, 2), -0.7278813123703003, dtype=dtype)
    mean = torch.tensor(-0.7571, dtype=torch.float32)
    std = torch.tensor(2.8184, dtype=torch.float32)
    released = latents.float() / (1.0 / std) + mean
    standard = latents * std.to(dtype) + mean.to(dtype)
    assert not torch.equal(standard, released)
    expected = released if reciprocal else standard
    actual = stage._denormalize_latents(latents, args)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    stage.decode(latents, args)
    decoded = vae.decode.call_args.args[0]
    assert torch.equal(decoded, expected.float())
    assert decoded.is_contiguous(memory_format=torch.channels_last_3d) == channels_last
    assert decoded.is_contiguous() != channels_last
    vae.handles_latent_denorm = True
    stage.decode(latents[:, :, 0], args)
    assert vae.decode.call_args.args[0].ndim == 4


def test_only_declared_models_scan_fp8_shards(monkeypatch, tmp_path):
    assert BaseDiT.supports_prequantized_fp8 is False
    assert MiniMaxH3Transformer3DModel.supports_prequantized_fp8 is True

    class MiniMaxH3Lookalike(torch.nn.Linear):
        param_names_mapping = {}

    path = str(tmp_path / "dense.safetensors")
    save_file({"weight": torch.ones(1, 1)}, path)
    scan = Mock(return_value=[])
    monkeypatch.setattr(fsdp_load, "_prequantized_fp8_prefixes", scan)
    for enabled in (False, True):
        if enabled:
            MiniMaxH3Lookalike.supports_prequantized_fp8 = True
        fsdp_load.maybe_load_fsdp_model(
            model_cls=MiniMaxH3Lookalike, init_params=dict(in_features=1, out_features=1, bias=False),
            weight_dir_list=[path], device=torch.device("cpu"), hsdp_replicate_dim=1, hsdp_shard_dim=1,
            default_dtype=torch.float32, param_dtype=torch.float32, reduce_dtype=torch.float32, training_mode=False)
        assert scan.called == enabled
    scan.assert_called_once_with([path])


@pytest.mark.parametrize("config", [Gen3CConfig(), Gen3CInferenceConfig()])
def test_tokenizer_vae_prefers_jit_then_checkpoint(monkeypatch, tmp_path, config):
    (tmp_path / "config.json").write_text('{"_class_name":"AutoencoderKLWan"}')
    (tmp_path / "tokenizer.pth").touch()
    adapter = Mock()
    monkeypatch.setattr(gen3c_tokenizer_vae, "AutoencoderKLGen3CTokenizer", adapter)
    args = SimpleNamespace(pipeline_config=config, model_paths={}, vae_cpu_offload=True)
    options = dict(device=torch.device("cpu"), dtype=torch.bfloat16, target_temporal_compression=8,
                   pixel_chunk_duration=121)
    component_loader.VAELoader().load(str(tmp_path), args)
    adapter.from_tokenizer_checkpoint.assert_called_once_with(str(tmp_path / "tokenizer.pth"), **options)
    for name in ("encoder.jit", "decoder.jit", "mean_std.pt"):
        (tmp_path / name).touch()
    component_loader.VAELoader().load(str(tmp_path), args)
    adapter.from_jit_tokenizer.assert_called_once_with(str(tmp_path), **options)
    assert adapter.from_tokenizer_checkpoint.call_count == 1


def test_gen3c_name_lookalike_does_not_dispatch_to_tokenizer_vae(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text('{"_class_name":"AutoencoderKLWan"}')
    (tmp_path / "tokenizer.pth").touch()
    adapter = Mock()
    monkeypatch.setattr(gen3c_tokenizer_vae, "AutoencoderKLGen3CTokenizer", adapter)
    monkeypatch.setattr(component_loader.ModelRegistry, "resolve_model_cls", lambda name: (torch.nn.Identity, name))
    args = SimpleNamespace(pipeline_config=Gen3CLookalikeConfig(), model_paths={}, vae_cpu_offload=True)
    with pytest.raises(ValueError, match=f"No safetensors files found in {tmp_path}"):
        component_loader.VAELoader().load(str(tmp_path), args)
    adapter.from_tokenizer_checkpoint.assert_not_called()
    adapter.from_jit_tokenizer.assert_not_called()


@pytest.mark.parametrize("config,special", [
    (Cosmos25Config(), True),
    (Cosmos25_14BConfig(), False),
    (Cosmos25LookalikeConfig(), False),
    (SimpleNamespace(vae_precision="bf16", vae_config=Mock()), False),
])
def test_wan_vae_checkpoint_dispatch(monkeypatch, tmp_path, config, special):
    (tmp_path / "config.json").write_text('{"_class_name":"AutoencoderKLWan"}')
    monkeypatch.setattr(cosmos25wanvae, "Cosmos25WanVAE", Mock())
    monkeypatch.setattr(component_loader.ModelRegistry, "resolve_model_cls", lambda name: (torch.nn.Identity, name))
    args = SimpleNamespace(pipeline_config=config, model_paths={}, vae_cpu_offload=True)
    error = FileNotFoundError if special else ValueError
    expected = (f"Missing Cosmos2.5 VAE weights: {tmp_path}/tokenizer.safetensors" if special else
                f"No safetensors files found in {tmp_path}")
    with pytest.raises(error) as caught:
        component_loader.VAELoader().load(str(tmp_path), args)
    assert str(caught.value) == expected


@pytest.mark.parametrize("model_cls,split,device", [
    (MiniMaxH3Transformer3DModel, False, "cpu"),
    (torch.nn.Identity, False, "meta"),
    (MiniMaxH3LayerwiseLookalike, False, "meta"),
    (MiniMaxH3Transformer3DModel, True, "meta"),
])
def test_layerwise_loading_and_split_mesh(monkeypatch, tmp_path, model_cls, split, device):
    (tmp_path / "config.json").write_text('{"_class_name":"CustomTransformer"}')
    (tmp_path / "weights.safetensors").touch()
    args = FastVideoArgs(model_path=str(tmp_path), pipeline_config=PipelineConfig())
    args.dit_layerwise_offload = True
    args.use_fsdp_inference = args.h3_encoder_split = split
    args.h3_encoder_workers = 2
    monkeypatch.setitem(sys.modules, "fastvideo.pipelines.basic.minimax_h3.encoder_split", None)
    monkeypatch.setattr(h3_encoder_split, "get_world_group", lambda: SimpleNamespace(world_size=5))
    mesh = Mock()
    monkeypatch.setattr(h3_encoder_split, "DeviceMesh", mesh)
    monkeypatch.setattr(component_loader.ModelRegistry, "resolve_model_cls", lambda name: (model_cls, name))
    monkeypatch.setattr(component_loader, "get_local_torch_device", lambda: torch.device("meta"))
    load = Mock(return_value=torch.nn.Linear(1, 1, dtype=torch.bfloat16))
    monkeypatch.setattr(component_loader, "maybe_load_fsdp_model", load)
    component_loader.TransformerLoader().load(str(tmp_path), args)
    assert load.call_args.kwargs["device"] == torch.device(device)
    assert load.call_args.kwargs["device_mesh"] is (mesh.return_value if split else None)
    if split:
        assert mesh.call_args.args[1].tolist() == [[2, 3, 4]]
        assert mesh.call_args.kwargs["mesh_dim_names"] == ("replicate", "shard")
    else:
        mesh.assert_not_called()
