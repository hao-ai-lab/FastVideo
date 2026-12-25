# NOTE: This is still a work in progress, and the checkpoints are not released yet.

import json
from pathlib import Path

from fastvideo import SamplingParam, VideoGenerator


def main() -> None:
    repo = "FastVideo/SFWan2.2-I2V-A14B-Preview-Diffusers"
    gen = VideoGenerator.from_pretrained(
        repo,
        num_gpus=1,
        use_fsdp_inference=False,  # set to True if GPU is out of memory
        dit_cpu_offload=True,  # DiT need to be offloaded for MoE
        dit_precision="fp32",
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        dmd_denoising_steps=[1000, 850, 700, 550, 350, 275, 200, 125],
        # Set pin_cpu_memory to false if CPU RAM is limited and there're no frequent CPU-GPU transfer
        pin_cpu_memory=True,
    )
    sp = SamplingParam.from_pretrained(repo)
    sp.num_frames, sp.width, sp.height, sp.seed = 81, 832, 480, 1000

    records = json.loads(Path("assets/prompts/mixkit_i2v.jsonl").read_text())
    for item in records:
        gen.generate_video(
            item["prompt"],
            image_path=item["image_path"],
            output_path="video_samples_self_forcing_causal_wan2_2_14B_i2v",
            save_video=True,
            sampling_param=sp,
        )


if __name__ == "__main__":
    main()
