# SPDX-License-Identifier: Apache-2.0
"""Generate RGB images from a detailed caption with Pyramid-JiT."""

import argparse

from fastvideo import VideoGenerator
from fastvideo.api import (
    EngineConfig,
    GenerationRequest,
    GeneratorConfig,
    OffloadConfig,
    OutputConfig,
    PipelineSelection,
    SamplingConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="", help="Caption for the negative guidance branch.")
    parser.add_argument("--model-path", default="Linum-AI/pjit-21k")
    parser.add_argument("--qwen-model-path", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0, help="Seed for the first image in the batch.")
    parser.add_argument("--num-images", type=int, default=1, help="Images to generate together, using consecutive seeds.")
    parser.add_argument("--output", default="outputs/pjit/image.png")
    args = parser.parse_args()
    for flag, value in (("--height", args.height), ("--width", args.width), ("--steps", args.steps),
                        ("--num-images", args.num_images)):
        if value < 1:
            parser.error(f"{flag} must be positive")

    generator = VideoGenerator.from_config(
        GeneratorConfig(
            model_path=args.model_path,
            engine=EngineConfig(num_gpus=1, offload=OffloadConfig(dit_layerwise=False, lazy_module_load=True)),
            pipeline=PipelineSelection(workload_type="t2i", experimental={"qwen_model_path": args.qwen_model_path}),
        ))
    try:
        generator.generate(
            GenerationRequest(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                sampling=SamplingConfig(
                    height=args.height,
                    width=args.width,
                    num_frames=1,
                    fps=1,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    true_cfg_scale=1.0,
                    use_embedded_guidance=False,
                    seed=args.seed,
                    num_videos_per_prompt=args.num_images,
                ),
                output=OutputConfig(output_path=args.output, save_video=True, return_frames=False),
            ))
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
