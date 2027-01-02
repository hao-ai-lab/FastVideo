"""MAGI-2 Preview text-to-video with generated audio at 1080p (10 s, 25 fps).

The release's 1080p path: the preview DiT generates the 896x512 clip and its
audio (100 steps), the 1080p refiner (sand-ai/MAGI-2-preview ``refiner/``, a
dense 6.7B DiT with 3D window attention) upsamples the video latent to
1920x1088 at twice the frame rate and refines it in 5 steps, and the Turbo VAE
decodes it. The audio comes from the preview.

Convert the release with its ``refiner/`` and ``turbo_vae/`` folders::

    python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \\
        --src /path/to/MAGI-2-preview --dst /path/to/MAGI-2-preview-FastVideo

then run, with MAGI2_MODEL_PATH pointing at the converted directory::

    MAGI2_MODEL_PATH=/path/to/MAGI-2-preview-FastVideo MAGI2_NUM_GPUS=2 \\
        python examples/inference/basic/basic_magi2_1080p.py
"""

import os
from pathlib import Path

from fastvideo import VideoGenerator

MODEL_PATH = os.environ.get("MAGI2_MODEL_PATH", "MAGI-2-preview-FastVideo")
OUTPUT_PATH = "video_samples_magi2"
PROMPT = (Path(__file__).resolve().parents[3] / "assets" / "prompts" / "magi2_preview_t2v.json").read_text()


def main():
    generator = VideoGenerator.from_pretrained(
        MODEL_PATH,
        num_gpus=int(os.environ.get("MAGI2_NUM_GPUS", "2")),
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
        # Loads the refiner (transformer_2/) and the Turbo VAE, and runs them
        # after the preview: 5 refiner steps with video CFG 2.0 by default
        # (refine_num_inference_steps / refine_guidance_scale override them).
        refine_enabled=True,
    )
    try:
        generator.generate({
            "prompt": PROMPT,
            "sampling": {
                "seed": 42
            },
            "output": {
                "output_path": OUTPUT_PATH,
                "output_video_name": "magi2_refiner_1080p_t2v",
                "save_video": True,
            },
        })
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
