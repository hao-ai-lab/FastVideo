# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy

from fastvideo.models.loader import fsdp_load
from fastvideo.models.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteScheduler
from fastvideo.models.wan import transformer as wan_transformer
from fastvideo.models.wan.anyflow import AnyFlowResidualNorm, AnyFlowTransformer3DModel
from fastvideo.models.wan.config import WanAnyFlowVideoConfig, WanVideoArchConfig
from fastvideo.models.wan.pipeline_config import WanAnyFlowT2VConfig
from fastvideo.pipelines.basic.wan.stages import anyflow
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch


def test_anyflow_fsdp_keeps_fp32_norms_replicated_inside_sharded_blocks(monkeypatch):
    monkeypatch.setattr(wan_transformer, "get_sp_world_size", lambda: 1)
    arch = WanVideoArchConfig(num_attention_heads=2, attention_head_dim=64, ffn_dim=256, num_layers=1,
                              text_dim=128, freq_dim=64, r_embedder=True, r_embedder_fusion="gated")
    with torch.device("meta"):
        model = AnyFlowTransformer3DModel(WanAnyFlowVideoConfig(arch_config=arch), {})

    sharded = {}
    monkeypatch.setattr(fsdp_load, "fully_shard", lambda module, **kwargs: sharded.update({module: kwargs}))
    fsdp_load.shard_model(model, cpu_offload=False, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
                          fsdp_shard_conditions=arch._fsdp_shard_conditions)
    block = model.blocks[0]
    norm = block.self_attn_residual_norm.norm
    norm_params = set(norm.parameters())
    assert norm_params
    assert norm not in sharded
    assert norm_params <= sharded[block]["ignored_params"]
    assert norm_params <= sharded[model]["ignored_params"]
    assert sharded[model.condition_embedder.time_embedder]["mp_policy"].param_dtype == torch.float32


@pytest.mark.parametrize("device_type", ["mps", "npu"])
def test_anyflow_scheduler_moves_fp32_sigmas_to_devices_without_fp64(monkeypatch, device_type):
    device = SimpleNamespace(type=device_type)
    original_to = torch.Tensor.to

    def to_cpu(tensor, *, device, dtype):
        assert device.type == device_type
        assert tensor.dtype == torch.float64
        return original_to(tensor, dtype=dtype)

    monkeypatch.setattr(torch.Tensor, "to", to_cpu)
    scheduler = FlowMapEulerDiscreteScheduler(shift=5.0)
    scheduler.set_inference_timesteps(4, device)
    assert scheduler.sigmas.dtype == scheduler.timesteps.dtype == torch.float32
    assert scheduler.sigmas.numel() == 5
    assert scheduler.sigmas[-1] == 0.0


def test_anyflow_normalizes_the_rounded_attention_residual():
    norm = torch.nn.LayerNorm(4, elementwise_affine=False)
    residual = torch.tensor([1, -2, 3, -4], dtype=torch.bfloat16)
    update = torch.tensor([0.101, -0.19, 0.45, 0.23], dtype=torch.bfloat16)
    gate = torch.tensor([0.41, 1.2, -0.71, 0.3])
    unrounded = residual.float() + update.float() * gate
    expected = unrounded.bfloat16()
    normalized, state = AnyFlowResidualNorm(norm)(residual, update, gate, None, None)
    torch.testing.assert_close(state, expected, rtol=0, atol=0)
    torch.testing.assert_close(normalized, norm(expected.float()), rtol=0, atol=0)
    assert not torch.equal(normalized, norm(unrounded))


@pytest.mark.parametrize("steps", [1, 4, 8])
def test_anyflow_pairs_each_source_with_the_next_timestep(monkeypatch, steps):
    device = torch.device("cpu")
    monkeypatch.setattr(anyflow, "get_local_torch_device", lambda: device)
    calls = []

    class Transformer(torch.nn.Module):
        def forward(self, hidden_states, encoder_hidden_states, timestep, r_timestep):
            assert hidden_states.dtype == encoder_hidden_states.dtype == torch.bfloat16
            calls.append((timestep.clone(), r_timestep.clone()))
            return torch.full_like(hidden_states, 0.75)

    stage = anyflow.AnyFlowDenoisingStage(Transformer(), FlowMapEulerDiscreteScheduler(shift=5.0))
    args = SimpleNamespace(pipeline_config=SimpleNamespace(dit_precision="bf16"),
                           dit_cpu_offload=False, dit_layerwise_offload=False)
    batch = ForwardBatch(data_type="video", num_inference_steps=steps, latents=torch.ones(1, 2, 3, 2, 2),
                         prompt_embeds=[torch.ones(1, 5, 2)], return_trajectory_latents=True)
    output = stage.forward(batch, args)
    sigmas = torch.tensor([5 * (steps - i) / (5 * steps - 4 * i) for i in range(steps + 1)],
                          dtype=torch.float64)
    expected = sigmas * 1000
    torch.testing.assert_close(torch.cat([t for t, _ in calls]), expected[:-1], rtol=0, atol=1e-12)
    torch.testing.assert_close(torch.cat([r for _, r in calls]), expected[1:], rtol=0, atol=1e-12)
    assert len(calls) == steps
    assert output.trajectory_latents.shape == (1, steps, 2, 3, 2, 2)
    sample = torch.ones(1, 2, 3, 2, 2, dtype=torch.bfloat16)
    for i in range(steps):
        sample = (sample.double() - (sigmas[i] - sigmas[i + 1]) * 0.75).bfloat16()
        torch.testing.assert_close(output.trajectory_latents[:, i], sample, rtol=0, atol=0)


@pytest.mark.parametrize(("override", "message"), [
    ({"image_path": "image.png"}, "does not accept image or video"),
    ({"references": ["image.png"]}, "does not accept image or video"),
    ({"video_path": "video.mp4"}, "does not accept image or video"),
    ({"guidance_scale": 3.0}, "fused guidance"),
    ({"true_cfg_scale": 3.0}, "fused guidance"),
    ({"height": 488}, "multiples of 16"),
    ({"num_frames": 82}, r"4n\+1"),
    ({"sigmas": [1.0]}, "checkpoint schedule"),
])
def test_anyflow_rejects_inputs_outside_text_to_video_contract(override, message):
    batch = ForwardBatch(data_type="video", **({"height": 480, "width": 832, "num_frames": 81} | override))
    with pytest.raises(ValueError, match=message):
        anyflow.AnyFlowInputValidationStage().forward(batch, None)


@pytest.mark.parametrize("true_cfg_scale", [None, 1.0])
def test_anyflow_accepts_fused_guidance_default(true_cfg_scale):
    batch = ForwardBatch(data_type="video", prompt="A paper boat", seed=42, height=480, width=832,
                         num_frames=81, num_inference_steps=4, guidance_scale=1.0, true_cfg_scale=true_cfg_scale)
    args = SimpleNamespace(pipeline_config=WanAnyFlowT2VConfig())
    result = anyflow.AnyFlowInputValidationStage().forward(batch, args)
    assert result.seeds == [42]
