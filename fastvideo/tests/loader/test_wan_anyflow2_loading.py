# SPDX-License-Identifier: Apache-2.0
"""Loader tests for WanTransformer3DModel with AnyFlow 2.0 curvature head."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import fastvideo.envs as envs
from fastvideo.configs.pipelines import PipelineConfig
from fastvideo.forward_context import set_forward_context
from fastvideo.models.loader import component_loader, fsdp_load
from fastvideo.models.loader.fsdp_load import load_model_from_full_model_state_dict
from fastvideo.models.wan.anyflow2_head import AnyFlow2CurvatureHead
from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
from fastvideo.models.wan.transformer import WanTransformer3DModel
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


def _identity_mapping(name: str) -> tuple[str, None, None]:
    return name, None, None


def _tiny_wan_config(num_horizon_basis: int) -> WanVideoConfig:
    arch = WanVideoArchConfig(
        num_attention_heads=2,
        attention_head_dim=24,
        num_layers=1,
        ffn_dim=64,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        patch_size=(1, 2, 2),
        num_horizon_basis=num_horizon_basis,
        horizon_basis_shift=10.0,
        horizon_num_train_timesteps=1000,
    )
    return WanVideoConfig(arch_config=arch)


def _init_deterministic_weights(model: torch.nn.Module, seed: int = 0) -> None:
    """Fill FastVideo layers (some allocate via torch.empty) with finite weights."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name and param.ndim == 1:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype) * 0.02)


def _capture_state_dict(monkeypatch) -> dict:
    captured: dict = {}
    real = fsdp_load.hf_to_custom_state_dict

    def spy(*args, **kwargs):
        custom_param_sd, reverse = real(*args, **kwargs)
        captured["sd"] = custom_param_sd
        return custom_param_sd, reverse

    monkeypatch.setattr(fsdp_load, "hf_to_custom_state_dict", spy)
    return captured


@pytest.mark.parametrize("strict", (True, False))
@pytest.mark.parametrize("training_mode", (False, True))
@pytest.mark.usefixtures("distributed_setup")
def test_fsdp_load_base_wan_checkpoint_into_anyflow2_transformer(
    monkeypatch,
    env_overrides,
    strict: bool,
    training_mode: bool,
) -> None:
    """Base Wan checkpoints (`proj_out.{weight,bias}`) load cleanly via fsdp_load."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    torch.manual_seed(0)

    # Build a tiny base Wan model with finite deterministic weights
    base_model = WanTransformer3DModel(config=_tiny_wan_config(0), hf_config={}).eval()
    _init_deterministic_weights(base_model, seed=0)
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    assert "proj_out.weight" in base_sd and "proj_out.bias" in base_sd

    # Instantiate AnyFlow 2.0 model on meta device (mirrors TransformerLoader)
    num_basis = 4
    with torch.device("meta"):
        anyflow_model = WanTransformer3DModel(config=_tiny_wan_config(num_basis), hf_config={})
    assert isinstance(anyflow_model.proj_out, AnyFlow2CurvatureHead)

    captured = _capture_state_dict(monkeypatch)
    info = load_model_from_full_model_state_dict(
        anyflow_model,
        iter(list(base_sd.items())),
        device=torch.device("cpu"),
        param_dtype=torch.float32,
        strict=strict,
        param_names_mapping=_identity_mapping,
        training_mode=training_mode,
    )
    assert info.missing_keys == []
    assert info.unexpected_keys == []
    if not training_mode:
        assert captured["sd"] == {}

    # Expanded parameters must record native basis_proj.* reverse keys so saving
    # and reloading never writes expanded shapes back under proj_out.{weight,bias}.
    assert "proj_out.weight" not in anyflow_model.reverse_param_names_mapping
    assert "proj_out.bias" not in anyflow_model.reverse_param_names_mapping
    assert anyflow_model.reverse_param_names_mapping["proj_out.basis_proj.weight"] == (
        "proj_out.basis_proj.weight",
        None,
        None,
    )
    assert anyflow_model.reverse_param_names_mapping["proj_out.basis_proj.bias"] == (
        "proj_out.basis_proj.bias",
        None,
        None,
    )

    expected_w = base_sd["proj_out.weight"].repeat(num_basis, 1)
    expected_b = base_sd["proj_out.bias"].repeat(num_basis)
    assert torch.allclose(anyflow_model.proj_out.basis_proj.weight, expected_w)
    assert torch.allclose(anyflow_model.proj_out.basis_proj.bias, expected_b)

    # Because every basis slice equals base proj_out and coefficients sum to 1,
    # forward output must match the base Wan model numerically.
    anyflow_model.eval()
    x = torch.randn(1, 4, 2, 4, 4, dtype=torch.float32)
    text = torch.randn(1, 3, 16, dtype=torch.float32)
    t = torch.tensor([800.0])
    r = torch.tensor([400.0])
    forward_batch = ForwardBatch(data_type="dummy")
    with torch.inference_mode(), set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=forward_batch
    ):
        base_out = base_model(hidden_states=x, encoder_hidden_states=text, timestep=t)
        anyflow_out = anyflow_model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=t,
            r_timestep=r,
        )
    assert torch.isfinite(base_out).all()
    assert torch.isfinite(anyflow_out).all()
    assert torch.allclose(anyflow_out, base_out, atol=1e-5, rtol=1e-5)


@pytest.mark.usefixtures("distributed_setup")
def test_fsdp_load_native_and_mixed_anyflow2_checkpoints(env_overrides) -> None:
    """Native `basis_proj.*` checkpoints load directly and take precedence over base keys."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    torch.manual_seed(1)

    num_basis = 4
    ref_model = WanTransformer3DModel(config=_tiny_wan_config(num_basis), hf_config={}).eval()
    _init_deterministic_weights(ref_model, seed=1)
    with torch.no_grad():
        ref_model.proj_out.basis_proj.weight.normal_(mean=0.0, std=0.05)
        ref_model.proj_out.basis_proj.bias.normal_(mean=0.0, std=0.05)
    native_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    # 1. Pure native checkpoint
    with torch.device("meta"):
        model_native = WanTransformer3DModel(config=_tiny_wan_config(num_basis), hf_config={})
    info = load_model_from_full_model_state_dict(
        model_native,
        iter(list(native_sd.items())),
        device=torch.device("cpu"),
        param_dtype=torch.float32,
        strict=True,
        param_names_mapping=_identity_mapping,
        training_mode=False,
    )
    assert info.missing_keys == [] and info.unexpected_keys == []
    assert torch.allclose(
        model_native.proj_out.basis_proj.weight,
        native_sd["proj_out.basis_proj.weight"],
    )
    assert torch.allclose(
        model_native.proj_out.basis_proj.bias,
        native_sd["proj_out.basis_proj.bias"],
    )

    # 2. Mixed checkpoint containing both base proj_out.* and native proj_out.basis_proj.*
    mixed_sd = dict(native_sd)
    out_dim = native_sd["proj_out.basis_proj.weight"].shape[0] // num_basis
    in_dim = native_sd["proj_out.basis_proj.weight"].shape[1]
    mixed_sd["proj_out.weight"] = torch.zeros(out_dim, in_dim)
    mixed_sd["proj_out.bias"] = torch.zeros(out_dim)

    with torch.device("meta"):
        model_mixed = WanTransformer3DModel(config=_tiny_wan_config(num_basis), hf_config={})
    info_mixed = load_model_from_full_model_state_dict(
        model_mixed,
        iter(list(mixed_sd.items())),
        device=torch.device("cpu"),
        param_dtype=torch.float32,
        strict=True,
        param_names_mapping=_identity_mapping,
        training_mode=False,
    )
    assert info_mixed.missing_keys == [] and info_mixed.unexpected_keys == []
    assert torch.allclose(
        model_mixed.proj_out.basis_proj.weight,
        native_sd["proj_out.basis_proj.weight"],
    )
    assert torch.allclose(
        model_mixed.proj_out.basis_proj.bias,
        native_sd["proj_out.basis_proj.bias"],
    )


def _wan_fastvideo_to_diffusers_name(name: str) -> str:
    """Invert WanVideoArchConfig.param_names_mapping for synthetic Diffusers checkpoints."""
    patterns = (
        (r"^patch_embedding\.proj\.(.*)$", r"patch_embedding.\1"),
        (r"^condition_embedder\.text_embedder\.fc_in\.(.*)$", r"condition_embedder.text_embedder.linear_1.\1"),
        (r"^condition_embedder\.text_embedder\.fc_out\.(.*)$", r"condition_embedder.text_embedder.linear_2.\1"),
        (r"^condition_embedder\.time_embedder\.mlp\.fc_in\.(.*)$", r"condition_embedder.time_embedder.linear_1.\1"),
        (r"^condition_embedder\.time_embedder\.mlp\.fc_out\.(.*)$", r"condition_embedder.time_embedder.linear_2.\1"),
        (r"^condition_embedder\.time_modulation\.linear\.(.*)$", r"condition_embedder.time_proj.\1"),
        (r"^blocks\.(\d+)\.(to_q|to_k|to_v|norm_q|norm_k)\.(.*)$", r"blocks.\1.attn1.\2.\3"),
        (r"^blocks\.(\d+)\.to_out\.(.*)$", r"blocks.\1.attn1.to_out.0.\2"),
        (r"^blocks\.(\d+)\.attn2\.to_out\.(.*)$", r"blocks.\1.attn2.to_out.0.\2"),
        (r"^blocks\.(\d+)\.ffn\.fc_in\.(.*)$", r"blocks.\1.ffn.net.0.proj.\2"),
        (r"^blocks\.(\d+)\.ffn\.fc_out\.(.*)$", r"blocks.\1.ffn.net.2.\2"),
        (r"^blocks\.(\d+)\.self_attn_residual_norm\.norm\.(.*)$", r"blocks.\1.norm2.\2"),
    )
    for pat, repl in patterns:
        new_name, count = re.subn(pat, repl, name)
        if count:
            return new_name
    return name


@pytest.mark.usefixtures("distributed_setup")
def test_transformer_loader_loads_base_wan_checkpoint_into_anyflow2(
    tmp_path,
    monkeypatch,
    env_overrides,
) -> None:
    """End-to-end TransformerLoader.load() from on-disk Diffusers Wan checkpoint."""
    env_overrides.enter_context(envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"))
    monkeypatch.setattr(component_loader, "get_local_torch_device", lambda: torch.device("cpu"))
    torch.manual_seed(2)

    base_model = WanTransformer3DModel(config=_tiny_wan_config(0), hf_config={}).to(torch.bfloat16).eval()
    _init_deterministic_weights(base_model, seed=2)
    diffusers_sd = {
        _wan_fastvideo_to_diffusers_name(k): v.detach().clone().contiguous()
        for k, v in base_model.state_dict().items()
    }
    assert "proj_out.weight" in diffusers_sd and "proj_out.bias" in diffusers_sd

    ckpt_dir = tmp_path / "transformer"
    ckpt_dir.mkdir()
    save_file(diffusers_sd, str(ckpt_dir / "diffusion_pytorch_model.safetensors"))
    config_json = {
        "_class_name": "WanTransformer3DModel",
        "num_attention_heads": 2,
        "attention_head_dim": 24,
        "num_layers": 1,
        "ffn_dim": 64,
        "in_channels": 4,
        "out_channels": 4,
        "text_dim": 16,
        "freq_dim": 16,
        "patch_size": [1, 2, 2],
    }
    (ckpt_dir / "config.json").write_text(json.dumps(config_json))

    num_basis = 4
    dit_cfg = _tiny_wan_config(num_basis)
    args = SimpleNamespace(
        pipeline_config=PipelineConfig(dit_config=dit_cfg, dit_precision="bf16"),
        override_transformer_cls_name=None,
        model_paths={},
        init_weights_from_safetensors=None,
        hsdp_replicate_dim=1,
        hsdp_shard_dim=1,
        dit_cpu_offload=True,
        pin_cpu_memory=False,
        use_fsdp_inference=False,
        training_mode=False,
        enable_torch_compile=False,
        torch_compile_kwargs=None,
        inference_torch_compile=False,
        VSA_tile_size=128,
        lora_path=None,
        lora_strength=1.0,
        inference_mode=True,
        dit_layerwise_offload=False,
    )

    loaded = component_loader.TransformerLoader().load(str(ckpt_dir), args)
    assert isinstance(loaded, WanTransformer3DModel)
    assert isinstance(loaded.proj_out, AnyFlow2CurvatureHead)
    assert loaded.proj_out.num_horizon_basis == num_basis
    assert torch.equal(
        loaded.proj_out.basis_proj.weight,
        diffusers_sd["proj_out.weight"].repeat(num_basis, 1),
    )
    assert torch.equal(
        loaded.proj_out.basis_proj.bias,
        diffusers_sd["proj_out.bias"].repeat(num_basis),
    )
