# SPDX-License-Identifier: Apache-2.0

import gc
from pathlib import Path

import pytest
import torch

from fastvideo import VideoGenerator
from fastvideo.api.schema import GenerationRequest, InputConfig, OutputConfig, RequestRuntimeConfig, SamplingConfig
from fastvideo.models.wan.pipeline_config import WanAnyFlowT2VConfig
from fastvideo.tests.utils import compute_video_ssim_torchvision

MODEL_PATH = Path("official_weights/anyflow-wan21-1.3b")
PROMPT = ("An astronaut runs smoothly and appears almost weightless on the lunar surface, "
          "as seen from a low-angle shot that highlights the vast, desolate background of the moon. "
          "The moon's craters and rocky terrain are clearly visible, creating a stark contrast against "
          "the running astronaut who moves with graceful, fluid motions.")


@pytest.mark.parametrize(("precision", "cases"), [
    ("fp32", ((64, 96, 9, 1), (64, 96, 9, 4), (64, 96, 9, 8))),
    ("bf16", ((480, 832, 81, 4),)),
], ids=("fp32-trajectories", "bf16-fsdp-video"))
def test_anyflow_matches_diffusers(tmp_path, precision, cases):
    if not torch.cuda.is_available():
        pytest.skip("AnyFlow checkpoint parity requires a CUDA GPU")
    if not (MODEL_PATH / "model_index.json").is_file():
        pytest.skip(f"Download the pinned AnyFlow checkpoint into {MODEL_PATH}")
    from diffusers import AnyFlowPipeline
    from diffusers.utils import export_to_video

    device = torch.device("cuda")
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    reference = AnyFlowPipeline.from_pretrained(
        MODEL_PATH, dtype={"default": dtype, "text_encoder": torch.float32}, local_files_only=True).to(device)
    reference.set_progress_bar_config(disable=True)
    expected = {}
    official_video = tmp_path / "diffusers.mp4"

    for height, width, frames, steps in cases:
        initial = torch.randn((1, 16, (frames - 1) // 4 + 1, height // 8, width // 8),
                              generator=torch.Generator("cpu").manual_seed(42))
        trajectory = []

        def capture(_pipe, _index, _timestep, tensors):
            trajectory.append(tensors["latents"].permute(0, 2, 1, 3, 4).cpu())
            return tensors

        output = reference(prompt=PROMPT,
                           height=height,
                           width=width,
                           num_frames=frames,
                           num_inference_steps=steps,
                           guidance_scale=1.0,
                           latents=initial.clone(),
                           callback_on_step_end=capture,
                           output_type="pil" if frames == 81 else "latent").frames
        expected[(height, width, frames, steps)] = (initial, torch.stack(trajectory, dim=1),
                                                    reference.scheduler.timesteps.cpu())
        if frames == 81:
            assert len(output[0]) == frames
            export_to_video(output[0], str(official_video), fps=16)
    del reference
    gc.collect()
    torch.cuda.empty_cache()

    generator = VideoGenerator.from_pretrained(str(MODEL_PATH),
                                               pipeline_config=WanAnyFlowT2VConfig(dit_precision=precision),
                                               num_gpus=1,
                                               attention_backend="TORCH_SDPA",
                                               use_fsdp_inference=precision == "bf16",
                                               dit_layerwise_offload=False,
                                               dit_cpu_offload=False,
                                               text_encoder_cpu_offload=True)
    try:
        for (height, width, frames, steps), (initial, trajectory, timesteps) in expected.items():
            torch.cuda.reset_peak_memory_stats()
            result = generator.generate(
                GenerationRequest(
                    prompt=PROMPT,
                    inputs=InputConfig(latents=initial),
                    sampling=SamplingConfig(height=height,
                                            width=width,
                                            num_frames=frames,
                                            fps=16,
                                            num_inference_steps=steps,
                                            seed=42),
                    runtime=RequestRuntimeConfig(return_trajectory_latents=True),
                    output=OutputConfig(output_path=str(tmp_path),
                                        output_video_name="fastvideo.mp4",
                                        save_video=frames == 81,
                                        return_frames=frames == 81),
                ))
            torch.testing.assert_close(result.trajectory_timesteps, timesteps, rtol=0, atol=1e-12)
            assert result.trajectory.shape == trajectory.shape
            actual = result.trajectory.float().flatten(2)
            target = trajectory.float().flatten(2)
            relative_l2 = (actual - target).norm(dim=-1) / target.norm(dim=-1)
            print(f"{height}x{width}, {frames} frames, {steps} steps: relative L2 {relative_l2.tolist()}")
            assert torch.isfinite(relative_l2).all()
            if precision == "fp32":
                assert relative_l2.max() < 5e-4
            if frames == 81:
                assert len(result.frames) == frames
                mean, minimum, _ = compute_video_ssim_torchvision(official_video, result.video_path)
                peak = torch.cuda.max_memory_allocated() / 2**20
                print(f"FastVideo: {result.generation_time:.2f}s, peak {peak:.0f} MiB")
                assert mean >= 0.98
                assert minimum >= 0.95
    finally:
        generator.shutdown()
