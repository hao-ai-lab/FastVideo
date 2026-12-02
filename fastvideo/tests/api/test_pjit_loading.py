# SPDX-License-Identifier: Apache-2.0
"""Exercise flat checkpoint loader policy without the release weights or a GPU."""

import json

import pytest
import torch
from safetensors.torch import save_file

from fastvideo import envs
from fastvideo.attention.backends.sdpa import SDPABackend
from fastvideo.configs.models.dits.pjit import PJiTArchConfig, PJiTConfig
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.models.dits import pjit as pjit_dit
from fastvideo.pipelines.basic.pjit import pjit_pipeline
from fastvideo.pipelines.lazy_module import is_lazy_module
from fastvideo.platforms import AttentionBackendEnum


@pytest.mark.parametrize("lazy_load", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("explicit_backend", [None, "FLASH_ATTN"], ids=["environment", "explicit"])
def test_transformer_uses_resolved_backend_on_materialization(tmp_path, monkeypatch, lazy_load, explicit_backend):
    arch = dict(dim=16, num_heads=2, num_layers=1, ffn_dim=24, refiner_blocks=0,
                adaln_rank=4, text_dim=4, text_len=4, freq_dim=8, bottleneck_dim=4, patch=(1, 2, 2),
                rope_max_positions=4)
    checkpoint = tmp_path / "pjit-21k"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model": "P-JiT 21K", "architecture": arch}), encoding="utf-8")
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
