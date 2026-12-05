"""MAGI-2 Preview image-to-video with generated audio (540p, 10 s, 12.5 fps).

Same model, conversion and hardware as ``basic_magi2.py``; the request adds
an ``image_path``. MAGI-2 conditions the whole clip on the image as clean
reference tokens next to the prompt (the prompt is told "The first frame
refers to <Figure 1>") instead of overwriting the first latent frame. The
image is letterboxed, never cropped.

    MAGI2_MODEL_PATH=/path/to/MAGI-2-preview-FastVideo MAGI2_NUM_GPUS=2 \\
        python examples/inference/basic/basic_magi2_i2v.py

The prompt and image are the release's own image-to-video example
(assets/sample_000.txt and assets/sample_000.jpeg of SandAI-org/MAGI-2-preview);
set MAGI2_IMAGE to a local path or URL to use another image.
"""

import os
from pathlib import Path

from fastvideo import VideoGenerator

MODEL_PATH = os.environ.get("MAGI2_MODEL_PATH", "MAGI-2-preview-FastVideo")
OUTPUT_PATH = "video_samples_magi2"
IMAGE = os.environ.get(
    "MAGI2_IMAGE", "https://raw.githubusercontent.com/SandAI-org/MAGI-2-preview/"
    "073c84f2102ec3c9287623113a103c14402770ad/assets/sample_000.jpeg")
PROMPT = (Path(__file__).resolve().parents[3] / "assets" / "prompts" / "magi2_preview_i2v.txt").read_text()


def main():
    generator = VideoGenerator.from_pretrained(
        MODEL_PATH,
        # Sequence parallelism also shards the 12 MoE heads per layer (expert
        # parallelism), so num_gpus must divide 12.
        num_gpus=int(os.environ.get("MAGI2_NUM_GPUS", "2")),
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    try:
        generator.generate({
            "prompt": PROMPT,
            "inputs": {
                "image_path": IMAGE
            },
            "sampling": {
                "seed": 42
            },
            "output": {
                "output_path": OUTPUT_PATH,
                "output_video_name": "magi2_preview_i2v",
                "save_video": True,
            },
        })
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
