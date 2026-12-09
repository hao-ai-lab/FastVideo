# SPDX-License-Identifier: Apache-2.0
"""Exercise flat checkpoint loader policy without the release weights or a GPU."""

import json

import pytest
import torch
from safetensors.torch import save_file

from fastvideo import envs
from fastvideo.api.compat import generator_config_to_fastvideo_args
from fastvideo.attention.backends.sdpa import SDPABackend
from fastvideo.configs.models.dits.pjit import PJiTArchConfig, PJiTConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.models.dits import pjit as pjit_dit
from fastvideo.pipelines.basic.pjit import pjit_pipeline
from fastvideo.pipelines.lazy_module import is_lazy_module
from fastvideo.platforms import AttentionBackendEnum


@pytest.fixture
def pjit_checkpoint(tmp_path):
    arch = dict(dim=16, num_heads=2, num_layers=1, ffn_dim=24, refiner_blocks=0,
                adaln_rank=4, text_dim=4, text_len=4, freq_dim=8, bottleneck_dim=4, patch=(1, 2, 2),
                rope_max_positions=4)
    checkpoint = tmp_path / "pjit-21k"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model": "P-JiT 21K", "architecture": arch}), encoding="utf-8")
    return checkpoint, arch


@pytest.mark.parametrize("lazy_load", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("explicit_backend", [None, "FLASH_ATTN"], ids=["environment", "explicit"])
def test_transformer_uses_resolved_backend_on_materialization(pjit_checkpoint, monkeypatch, lazy_load, explicit_backend):
    checkpoint, arch = pjit_checkpoint
    requests = []

    def record_backend(*args, requested, **kwargs):
        requests.append(requested)
        return SDPABackend

    monkeypatch.setattr(pjit_dit, "get_attn_backend", record_backend)
    monkeypatch.setattr(pjit_pipeline, "get_local_torch_device", lambda: torch.device("cpu"))
    with envs.FASTVIDEO_ATTENTION_BACKEND.override(None):
        model = pjit_dit.PyramidJiT(PJiTConfig(arch_config=PJiTArchConfig(**arch)))
    save_file(model.state_dict(), checkpoint / "model.safetensors")
    requests.clear()

    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        args = FastVideoArgs.from_kwargs(model_path=str(checkpoint), workload_type="t2i",
                                        attention_backend=explicit_backend, lazy_module_load=lazy_load,
                                        dit_layerwise_offload=False)
    pipeline = pjit_pipeline.PJiTPipeline.__new__(pjit_pipeline.PJiTPipeline)
    pipeline.model_path = str(checkpoint)
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("SAGE_ATTN"):
        modules = pipeline.load_modules(args, {"text_encoder": object(), "tokenizer": object()})
        transformer = modules["transformer"]
        assert is_lazy_module(transformer) == lazy_load
        if lazy_load:
            assert requests == []
            transformer = transformer.materialize()

    expected = AttentionBackendEnum[explicit_backend or "TORCH_SDPA"]
    assert requests == [expected]
    assert transformer.config._resolved_attention_backend is expected


@pytest.mark.parametrize("lazy_load", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("sharded", [False, True], ids=["file", "directory"])
def test_pjit_loads_transformer_weights_override(pjit_checkpoint, tmp_path, monkeypatch, lazy_load, sharded):
    checkpoint, arch = pjit_checkpoint
    monkeypatch.setattr(pjit_pipeline, "get_local_torch_device", lambda: torch.device("cpu"))
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        model = pjit_dit.PyramidJiT(PJiTConfig(arch_config=PJiTArchConfig(**arch)))
        state = model.state_dict()
        weight = "head.proj.weight"
        state[weight] = torch.zeros_like(state[weight])
        if not sharded:
            save_file(state, checkpoint / "model.safetensors")
        replacement = torch.full_like(state[weight], 2.0)
        state[weight] = replacement
        if sharded:
            override = tmp_path / "weights"
            override.mkdir()
            save_file({weight: state.pop(weight)}, override / "part-1.safetensors")
            save_file(state, override / "part-2.safetensors")
        else:
            override = tmp_path / "override.safetensors"
            save_file(state, override)

        args = generator_config_to_fastvideo_args({
            "model_path": str(checkpoint),
            "engine": {"offload": {"dit_layerwise": False, "lazy_module_load": lazy_load}},
            "pipeline": {"workload_type": "t2i", "components": {"transformer_weights": str(override)}},
        })
        pipeline = pjit_pipeline.PJiTPipeline.__new__(pjit_pipeline.PJiTPipeline)
        pipeline.model_path = str(checkpoint)
        transformer = pipeline.load_modules(args, {"text_encoder": object(), "tokenizer": object()})["transformer"]
        assert is_lazy_module(transformer) == lazy_load
        if lazy_load:
            transformer = transformer.materialize()
    assert transformer.config.arch_config.dim == arch["dim"]
    torch.testing.assert_close(transformer.state_dict()[weight], replacement, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["missing.safetensors", "checkpoint.pt"])
def test_pjit_rejects_invalid_transformer_weights_path(pjit_checkpoint, tmp_path, name):
    checkpoint, arch = pjit_checkpoint
    override = tmp_path / name
    if override.suffix == ".pt":
        override.touch()
    args = FastVideoArgs.from_kwargs(model_path=str(checkpoint), workload_type="t2i",
                                    init_weights_from_safetensors=str(override))
    config = PJiTConfig(arch_config=PJiTArchConfig(**arch))
    with pytest.raises(ValueError, match="transformer_weights must point to a local .safetensors file or directory"):
        pjit_pipeline._load_transformer(checkpoint, config, torch.device("cpu"), args)


def test_pjit_rejects_duplicate_transformer_weights(pjit_checkpoint, tmp_path):
    checkpoint, arch = pjit_checkpoint
    override = tmp_path / "weights"
    override.mkdir()
    save_file({"duplicate.weight": torch.zeros(1)}, override / "part-1.safetensors")
    save_file({"duplicate.weight": torch.ones(1)}, override / "part-2.safetensors")
    args = FastVideoArgs.from_kwargs(model_path=str(checkpoint), workload_type="t2i",
                                    init_weights_from_safetensors=str(override))
    config = PJiTConfig(arch_config=PJiTArchConfig(**arch))
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"), pytest.raises(
            ValueError, match="Duplicate P-JiT checkpoint parameter 'duplicate.weight'"):
        pjit_pipeline._load_transformer(checkpoint, config, torch.device("cpu"), args)
