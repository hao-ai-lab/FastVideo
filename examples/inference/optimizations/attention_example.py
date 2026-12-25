from __future__ import annotations

import os
import time

from fastvideo import VideoGenerator


def main() -> None:
    os.environ["FASTVIDEO_ATTENTION_BACKEND"] = "FLASH_ATTN"
    t0 = time.perf_counter()
    gen = VideoGenerator.from_pretrained(
        model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        num_gpus=1,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    print(f"Model loading time: {time.perf_counter() - t0:.2f} seconds")

    t1 = time.perf_counter()
    gen.generate_video(
        prompt=(
            "Will Smith casually eats noodles, his relaxed demeanor contrasting with the energetic "
            "background of a bustling street food market. The scene captures a mix of humor and "
            "authenticity. Mid-shot framing, vibrant lighting."
        ),
        seed=1024,
        output_path="example_outputs/",
    )
    print(f"Video generation time: {time.perf_counter() - t1:.2f} seconds")
    print(f"Total execution time: {time.perf_counter() - t0:.2f} seconds")


if __name__ == "__main__":
    main()
