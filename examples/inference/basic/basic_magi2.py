"""MAGI-2 Preview text-to-video with generated audio (540p, 10 s, 12.5 fps).

MAGI-2 Preview (sand-ai/MAGI-2-preview) is a 114B-parameter mixture-of-experts
DiT, 228 GB in bf16. FastVideo splits its experts across the sequence-parallel
GPUs: on 2 GPUs each one holds about 120 GB of weights.

Convert the release first (no large tensor is copied)::

    python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \\
        --src /path/to/MAGI-2-preview --dst /path/to/MAGI-2-preview-FastVideo

then run, with MAGI2_MODEL_PATH pointing at the converted directory::

    MAGI2_MODEL_PATH=/path/to/MAGI-2-preview-FastVideo MAGI2_NUM_GPUS=2 \\
        python examples/inference/basic/basic_magi2.py

The model is trained on long structured JSON captions. This prompt is the
release's own text-to-video example (assets/sample_enhanced_t2v.json); its
README ships system prompts for an LLM that writes such captions from a plain
description. Plain-text prompts work too, with less control.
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
        # Sequence parallelism also shards the 12 MoE heads per layer (expert
        # parallelism), so num_gpus must divide 12.
        num_gpus=int(os.environ.get("MAGI2_NUM_GPUS", "2")),
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        # The 27B Qwen3.5 text encoder waits on the CPU and visits the GPU only
        # to encode the prompts.
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    try:
        generator.generate({
            "prompt": PROMPT,
            "sampling": {
                "seed": 42
            },
            "output": {
                "output_path": OUTPUT_PATH,
                # The default file name is the prompt's first 100 characters,
                # which for a JSON caption is mostly braces.
                "output_video_name": "magi2_preview_t2v",
                "save_video": True,
            },
        })
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
