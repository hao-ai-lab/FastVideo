# SPDX-License-Identifier: Apache-2.0
"""CPU parity with the released pipeline, using small random weights and fixed prompt embeddings.

Put the reviewed pipeline_moss_image.py from OpenMOSS-Team/MOSS-Image-SFT on PYTHONPATH.
The reference requires diffusers >= 0.38. No model downloads or GPU are needed.
"""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("skip", [(), (22,)])
@torch.inference_mode()
def test_reference_image_ssim(monkeypatch, skip):
    reference = pytest.importorskip("pipeline_moss_image")
    ssim = pytest.importorskip("pytorch_msssim").ssim
    from diffusers import AutoencoderKLFlux2 as ReferenceVAE

    from fastvideo.configs.models.dits.moss_image import MossImageArchConfig, MossImageConfig
    from fastvideo.configs.pipelines.moss_image import MossImagePipelineConfig
    from fastvideo.models.dits.moss_image import MOSSImageTransformer
    from fastvideo.models.schedulers.scheduling_moss_image import MOSSImageScheduler
    from fastvideo.models.vaes.flux2vae import AutoencoderKLFlux2
    from fastvideo.pipelines.basic.flux_2.flux_2_latent_preparation import Flux2LatentPreparationStage
    from fastvideo.pipelines.basic.moss_image.stages import MossImageDenoisingStage
    from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
    from fastvideo.pipelines.stages import DecodingStage, TimestepPreparationStage

    for module in ("fastvideo.distributed", "fastvideo.pipelines.stages.timestep_preparation",
                   "fastvideo.pipelines.stages.denoising", "fastvideo.pipelines.stages.decoding"):
        monkeypatch.setattr(f"{module}.get_local_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr("fastvideo.pipelines.stages.denoising.get_world_group", lambda: SimpleNamespace(local_rank=0))

    monkeypatch.setenv("FASTVIDEO_ATTENTION_BACKEND", "TORCH_SDPA")
    torch.manual_seed(2095)
    arch = dict(dim=32, ffn_dim=48, num_heads=2, num_layers=24, text_dim=12, freq_dim=8, latent_channels=8)
    ref_dit = reference.MOSSImageTransformer(**arch).eval().bfloat16()
    ref_vae = ReferenceVAE(block_out_channels=(32, 32, 64, 64), decoder_block_out_channels=(32, 32, 32, 32),
                           latent_channels=2, layers_per_block=1).eval()
    ref_vae.bn.running_mean.normal_()
    ref_vae.bn.running_var.uniform_(0.5, 2.)
    pipe = reference.MOSSImagePipeline(ref_dit, reference.MOSSImageScheduler(), vae=ref_vae)
    positive = torch.randn(1, 5, 12, dtype=torch.bfloat16)
    negative = torch.randn(1, 2, 12, dtype=torch.bfloat16)
    sampling = dict(width=48, height=32, num_inference_steps=4, guidance_scale=3.)
    expected = pipe(prompt_embeds=positive, negative_prompt_embeds=negative, uncond_skip_layers=skip,
                    generator=torch.Generator().manual_seed(42), output_type="pt", **sampling).images

    config = MossImagePipelineConfig(dit_config=MossImageConfig(arch_config=MossImageArchConfig(**arch)),
                                     slg_layers=skip)
    config.vae_config.update_model_arch(dict(ref_vae.config))
    dit = MOSSImageTransformer(config.dit_config, {}).eval().bfloat16()
    vae = AutoencoderKLFlux2(config.vae_config).eval()
    dit.load_state_dict(ref_dit.state_dict(), strict=True)
    vae.load_state_dict(ref_vae.state_dict(), strict=True)
    scheduler = MOSSImageScheduler()
    args = SimpleNamespace(pipeline_config=config, disable_autocast=True, dit_cpu_offload=False,
                           dit_layerwise_offload=False, vae_cpu_offload=False, output_type="pil",
                           model_loaded={"transformer": True, "vae": True})
    batch = ForwardBatch(data_type="image", generator=torch.Generator().manual_seed(42),
                         prompt_embeds=[positive], negative_prompt_embeds=[negative], **sampling)
    for stage in (Flux2LatentPreparationStage(scheduler, dit, latent_dtype=torch.float32),
                  TimestepPreparationStage(scheduler), MossImageDenoisingStage(dit, scheduler), DecodingStage(vae)):
        batch = stage(batch, args)
    actual = batch.output.squeeze(2)
    score = ssim(actual, expected, data_range=1.)
    print(f"uncond_skip_layers={skip}, SSIM={score.item():.8f}")
    assert score > 0.9999
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
