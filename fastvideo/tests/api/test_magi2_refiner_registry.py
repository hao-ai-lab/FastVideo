# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 1080p refiner: preset, pipeline-config and converter contracts (CPU only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from fastvideo.api.presets import get_preset
from fastvideo.configs.models.dits.magi2_refiner import Magi2RefinerArchConfig
from fastvideo.configs.pipelines.magi2 import Magi2T2VConfig


def _converter():
    path = Path(__file__).resolve().parents[3] / "scripts" / "checkpoint_conversion" / "convert_magi2_to_fastvideo.py"
    spec = importlib.util.spec_from_file_location("convert_magi2_to_fastvideo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_magi2_1080p_preset_matches_pipeline_config():
    preset = get_preset("magi2_refiner_1080p", "magi2")
    preview = get_preset("magi2_preview_540p", "magi2")
    # The preview half is the 540p preset.
    assert preset.defaults == preview.defaults
    refine = preset.stage_defaults["refine"]
    config = Magi2T2VConfig()
    assert (refine["height"], refine["width"]) == (config.refiner_height, config.refiner_width) == (1088, 1920)
    assert refine["num_inference_steps"] == config.refiner_num_inference_steps == 5
    assert refine["guidance_scale"] == config.refiner_guidance_scale == 2.0
    assert (config.refiner_flow_shift, config.refiner_noise_level) == (5.0, 220)
    assert config.video_decoder == "auto"


def test_magi2_video_decoder_is_validated():
    with pytest.raises(ValueError, match="video_decoder"):
        Magi2T2VConfig(video_decoder="tiny")


def test_refiner_arch_matches_release_config():
    arch = Magi2RefinerArchConfig()
    assert (arch.num_layers, arch.hidden_size, arch.num_heads_q, arch.num_heads_kv) == (30, 4096, 32, 8)
    assert arch.mm_layers == (0, 1, 28, 29)
    assert arch.local_attn_layers == tuple(range(30))
    assert (arch.window_block_size, arch.window_block_radius) == ((8, 4, 4), (2, 2, 2))
    converter = _converter()
    written = Magi2RefinerArchConfig()
    written_fields = {k: v for k, v in converter.REFINER_CONFIG.items() if not k.startswith("_")}
    for key, value in written_fields.items():
        assert getattr(written, key) == (tuple(value) if isinstance(value, list) else value), key


def test_turbo_vae_conversion_prefers_ema_and_strips_prefix(tmp_path):
    converter = _converter()
    src = tmp_path / "src" / "turbo_vae"
    src.mkdir(parents=True)
    (src / converter.TURBO_VAE_CONFIG_NAME).write_text(json.dumps({"latent_channels": 48}))
    ema = {
        "module.decoder.conv_in.weight": torch.ones(2),
        "module.aligned_feature_projection_heads.0.weight": torch.zeros(1),
    }
    torch.save({"state_dict": {"module.decoder.conv_in.weight": torch.zeros(2)}, "ema_state_dict": ema},
               src / "checkpoint.ckpt")
    dst = tmp_path / "dst"
    dst.mkdir()
    assert converter.write_turbo_vae(tmp_path / "src", dst)
    from safetensors.torch import load_file
    weights = load_file(str(dst / "turbo_vae" / "diffusion_pytorch_model.safetensors"))
    assert list(weights) == ["decoder.conv_in.weight"]
    assert torch.equal(weights["decoder.conv_in.weight"], torch.ones(2))
    assert json.loads((dst / "turbo_vae" / "config.json").read_text()) == {"latent_channels": 48}


def test_model_index_lists_refiner_and_turbo_vae(tmp_path):
    converter = _converter()
    converter.write_model_index(tmp_path, refiner=True, turbo_vae=True)
    index = json.loads((tmp_path / "model_index.json").read_text())
    assert index["transformer_2"] == ["diffusers", "Magi2RefinerTransformer"]
    assert index["turbo_vae"] == "turbo_vae"
    converter.write_model_index(tmp_path)
    index = json.loads((tmp_path / "model_index.json").read_text())
    assert "transformer_2" not in index and "turbo_vae" not in index
