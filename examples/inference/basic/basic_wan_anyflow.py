# SPDX-License-Identifier: Apache-2.0

import argparse

from fastvideo import VideoGenerator
from fastvideo.api.schema import GenerationRequest, OutputConfig, SamplingConfig

MODEL_ID = "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers"
PROMPT = ("An astronaut runs smoothly and appears almost weightless on the lunar surface, "
          "as seen from a low-angle shot that highlights the vast, desolate background of the moon. "
          "The moon's craters and rocky terrain are clearly visible, creating a stark contrast against "
          "the running astronaut who moves with graceful, fluid motions.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AnyFlow Wan2.1 1.3B text-to-video inference.")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--output", default="video_samples")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generator = VideoGenerator.from_pretrained(args.model, num_gpus=1, text_encoder_cpu_offload=True)
    try:
        generator.generate(
            GenerationRequest(
                prompt=args.prompt,
                sampling=SamplingConfig(height=480,
                                        width=832,
                                        num_frames=81,
                                        fps=16,
                                        guidance_scale=1.0,
                                        num_inference_steps=args.steps,
                                        seed=args.seed),
                output=OutputConfig(output_path=args.output, return_frames=False),
            ))
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
