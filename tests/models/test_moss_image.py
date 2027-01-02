# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the native MOSS-Image transformer and its two-pass CFG sampler."""

from types import SimpleNamespace

import pytest
import torch

from fastvideo import envs
from fastvideo.forward_context import get_forward_context, set_forward_context


@pytest.fixture(autouse=True)
def cpu_attention():
    with envs.FASTVIDEO_ATTENTION_BACKEND.override("TORCH_SDPA"):
        yield


def tiny_model():
    from fastvideo.configs.models.dits.moss_image import MossImageArchConfig, MossImageConfig
    from fastvideo.models.dits.moss_image import MOSSImageTransformer

    arch = MossImageArchConfig(dim=32, ffn_dim=48, num_heads=2, num_layers=24, text_dim=12,
                               freq_dim=8, latent_channels=8)
    return MOSSImageTransformer(MossImageConfig(arch_config=arch), hf_config={}).eval()


@torch.no_grad()
def test_dit_mapping_and_skip():
    model = tiny_model()
    assert len(model.text_embedder.blocks) == 2
    assert {key for key in model.state_dict() if key.startswith("layers.22.proj.")} == {
        f"layers.22.proj.{name}.weight" for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    }
    image, text, time = torch.randn(1, 8, 2, 3), torch.randn(1, 4, 12), torch.tensor([750.])
    calls = []
    model.layers[22].register_forward_hook(lambda *args: calls.append(22))
    with set_forward_context(current_timestep=0, attn_metadata=None):
        standard = model(image, text, time)
        disabled = model(image, text, time, skip_layers=())
        skipped = model(image, text, time, skip_layers=(22,))
    assert standard.shape == image.shape
    torch.testing.assert_close(standard, disabled, atol=0, rtol=0)
    assert calls == [22, 22]
    assert not torch.equal(standard, skipped)


@pytest.mark.parametrize("indices", [(-1,), (24,), (True,)])
def test_invalid_skip_layers(indices):
    with pytest.raises(ValueError, match="skip_layers"):
        tiny_model()(torch.randn(1, 8, 2, 3), torch.randn(1, 4, 12), torch.tensor([750.]), skip_layers=indices)


@torch.no_grad()
def test_masked_text_never_reaches_refiners_or_joint_attention():
    model = tiny_model().bfloat16()
    text = torch.randn(1, 6, 12, dtype=torch.bfloat16)
    mask = torch.tensor([[False, True, True, False, True, False]])
    image = torch.randn(1, 8, 2, 3)
    time = torch.tensor([1000.])
    with set_forward_context(current_timestep=0, attn_metadata=None):
        with pytest.raises(ValueError, match="binary"):
            model(image, text, time, encoder_attention_mask=mask.int() * 2)
        masked = model(image, text, time, encoder_attention_mask=mask)
        cropped = model(image, text[:, mask[0]], time)
        with pytest.raises(ValueError, match="text token"):
            model(image, text, time, encoder_attention_mask=~torch.ones_like(mask))
    assert masked.dtype == torch.float32
    assert model.rope.bands.dtype == torch.float32
    torch.testing.assert_close(masked, cropped, atol=0, rtol=0)


def test_nearest_grid_schedule():
    from fastvideo.models.schedulers.scheduling_moss_image import MOSSImageScheduler

    scheduler = MOSSImageScheduler()
    scheduler.set_timesteps(50, device="cpu")
    # Rounded timesteps from the released scheduler, including the shifted lower endpoint.
    expected = [1000, 996, 992, 987, 983, 978, 973, 968, 963, 957, 952, 946, 939, 933, 926, 919, 912, 905,
                897, 888, 880, 871, 861, 851, 840, 829, 817, 805, 791, 777, 762, 746, 729, 711, 692, 671,
                648, 623, 597, 568, 536, 501, 463, 421, 373, 321, 261, 193, 115, 24]
    assert scheduler.timesteps.round().int().tolist() == expected
    assert scheduler.sigmas[-1].item() == 0
    scheduler.set_timesteps(1000, device="cpu")
    assert len(scheduler.timesteps) < 1000
    assert torch.all(scheduler.sigmas[:-1] > scheduler.sigmas[1:])
    scheduler.set_shift(1.)
    scheduler.set_timesteps(2)
    torch.testing.assert_close(scheduler.sigmas, torch.tensor([1., .001, 0.]))


def test_checkpoint_geometry_and_refiner_replication():
    from fastvideo.configs.models.dits.moss_image import MossImageConfig
    from fastvideo.models.dits.moss_image import MOSSImageTransformer
    from fastvideo.models.loader.utils import get_param_names_mapping

    config = MossImageConfig()
    with torch.device("meta"):
        model = MOSSImageTransformer(config, hf_config={})
    assert (model.num_attention_heads, len(model.layers), model.num_channels_latents) == (24, 42, 128)
    assert sum(p.numel() for p in model.parameters()) == 5_082_308_608
    assert len(model.state_dict()) == 463
    mapping = get_param_names_mapping(model.param_names_mapping)
    for key in model.state_dict():
        assert mapping(key) == mapping(f"transformer.{key}") == (key, None, None)
    shard, = model._fsdp_shard_conditions
    assert shard("layers.22", model.layers[22])
    assert not shard("text_embedder.blocks.0", model.text_embedder.blocks[0])


class _Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return messages[0]["content"]

    def __call__(self, text, *, return_tensors, truncation, max_length):
        assert return_tensors == "pt" and truncation and max_length == 4096
        return {"input_ids": torch.tensor([[1, 2, 3] if text else [4, 5]])}


class _Encoder(torch.nn.Module):
    def forward(self, input_ids, output_hidden_states):
        assert not output_hidden_states
        return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1).expand(-1, -1, 12).bfloat16())


class _VAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_quant_conv = torch.nn.Conv2d(2, 2, 1)
        self.bn = torch.nn.BatchNorm2d(8, affine=False)
        self.bn.running_mean.copy_(torch.arange(8))
        self.bn.running_var.fill_(4.)
        self.config = SimpleNamespace(batch_norm_eps=1e-4)

    def decode(self, z):
        self.decoded = z
        return SimpleNamespace(sample=torch.nn.functional.interpolate(z[:, :1].expand(-1, 3, -1, -1), scale_factor=8))


@pytest.mark.parametrize(("layers", "start", "guidance", "offload"), [
    ((), 0, 3., False),
    ((22,), 0, 3., False),
    ((22,), 1, 3., True),
    ((1, 22), 0, 1., False),
])
@torch.no_grad()
def test_pipeline_cfg_and_slg(monkeypatch, layers, start, guidance, offload):
    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
    from fastvideo.models.schedulers.scheduling_moss_image import MOSSImageScheduler
    from fastvideo.pipelines.basic.moss_image.moss_image_pipeline import MossImagePipeline
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch

    for module in ("fastvideo.distributed", "fastvideo.pipelines.basic.moss_image.stages",
                   "fastvideo.pipelines.stages.timestep_preparation", "fastvideo.pipelines.stages.denoising",
                   "fastvideo.pipelines.stages.decoding"):
        monkeypatch.setattr(f"{module}.get_local_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr("fastvideo.pipelines.stages.denoising.get_world_group", lambda: SimpleNamespace(local_rank=0))
    model, vae, scheduler = tiny_model().bfloat16(), _VAE(), MOSSImageScheduler()
    config = MossImagePipelineConfig(dit_config=model.config, slg_layers=layers, slg_start_step=start)
    args = SimpleNamespace(pipeline_config=config, disable_autocast=True, dit_cpu_offload=False,
                           dit_layerwise_offload=offload, vae_cpu_offload=False, text_encoder_cpu_offload=False,
                           model_loaded={"transformer": True, "vae": True}, output_type="pil",
                           enable_stage_verification=True)
    pipeline = object.__new__(MossImagePipeline)
    pipeline.modules = dict(transformer=model, scheduler=scheduler, vae=vae,
                            tokenizer=_Tokenizer(), text_encoder=_Encoder())
    pipeline._stages, pipeline._stage_name_mapping = [], {}
    pipeline.create_pipeline_stages(args)
    batch = ForwardBatch(data_type="image", prompt="字", seed=17, height=32, width=48, num_inference_steps=2,
                         guidance_scale=guidance, prompt_attention_mask=[], negative_attention_mask=[])
    calls = []

    def record_block(*_):
        context = get_forward_context()
        calls.append((context.current_timestep, context.forward_batch.is_cfg_negative))

    handle = model.layers[22].proj["q"].register_forward_hook(record_block)
    for stage in pipeline._stages:
        batch = stage(batch, args)
    handle.remove()
    assert calls == [(step, negative) for step in range(2) for negative in (False, True)
                     if not negative or (guidance != 1 and (not layers or step < start))]
    assert batch.output.shape == (1, 3, 1, 32, 48)
    assert batch.latents.dtype == vae.decoded.dtype == torch.float32

    # Independent two-pass CFG/Euler loop, including fp32 initial noise and the packed-to-planar VAE boundary.
    latent = torch.randn((1, 8, 1, 2, 3), generator=torch.Generator().manual_seed(17))
    for i, t in enumerate(scheduler.timesteps):
        with set_forward_context(i, None):
            velocity = model(latent, batch.prompt_embeds, t)
            if guidance != 1:
                negative = model(latent, batch.negative_prompt_embeds, t, skip_layers=layers if i >= start else ())
                velocity = negative + guidance * (velocity - negative)
        latent = latent + (scheduler.sigmas[i + 1] - scheduler.sigmas[i]) * velocity
    torch.testing.assert_close(batch.latents, latent, rtol=0, atol=0)
    unpacked = torch.nn.functional.pixel_shuffle(latent.squeeze(2) * (4.0001**.5) + torch.arange(8)[:, None, None], 2)
    torch.testing.assert_close(vae.decoded, unpacked)


@pytest.mark.parametrize(("decoder_widths", "expected"), [(None, 512), ([96, 192, 384, 384], 384)])
def test_flux2_vae_decoder_geometry(decoder_widths, expected):
    from fastvideo.configs.models.vaes.flux2vae import Flux2VAEConfig
    from fastvideo.models.vaes.flux2vae import AutoencoderKLFlux2

    config = Flux2VAEConfig()
    values = {"latent_channels": 32, "patch_size": [2, 2]}
    if decoder_widths is not None:
        values["decoder_block_out_channels"] = decoder_widths
    config.update_model_arch(values)
    with torch.device("meta"):
        vae = AutoencoderKLFlux2(config)
    assert vae.encoder.conv_out.weight.shape == (64, 512, 3, 3)
    assert vae.decoder.conv_in.weight.shape == (expected, 32, 3, 3)
    assert vae.bn.running_mean.shape == (128,)


@pytest.mark.parametrize("provided", [False, True])
def test_flux2_latent_dtype_is_opt_in(monkeypatch, provided):
    from fastvideo.configs.pipelines.flux_2 import Flux2PipelineConfig
    from fastvideo.pipelines.basic.flux_2.flux_2_latent_preparation import Flux2LatentPreparationStage
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch

    monkeypatch.setattr("fastvideo.distributed.get_local_torch_device", lambda: torch.device("cpu"))
    args = SimpleNamespace(pipeline_config=Flux2PipelineConfig())
    for requested in (None, torch.float32):
        stage = Flux2LatentPreparationStage(None, SimpleNamespace(num_channels_latents=128), latent_dtype=requested)
        batch = ForwardBatch(data_type="image", width=48, height=32, prompt_embeds=[torch.zeros(1, 2, 8).bfloat16()])
        if provided:
            batch.latents = torch.ones((1, 128, 1, 2, 3), dtype=torch.float16)
        latent = stage.forward(batch, args).latents
        assert latent.dtype == (requested or (torch.float16 if provided else torch.bfloat16))
        assert latent.shape == (1, 128, 1, 2, 3)


@pytest.mark.parametrize("width, height", [(17, 32), (48, 0), (-16, 32)])
def test_rejects_invalid_canvas(width, height):
    from fastvideo.pipelines.basic.moss_image.stages import MossImageInputStage
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch

    batch = ForwardBatch(data_type="image", prompt="cat", seed=42, width=width, height=height)
    with pytest.raises(ValueError, match="multiples of 16"):
        MossImageInputStage().forward(batch, SimpleNamespace())
