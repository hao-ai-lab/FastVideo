# SPDX-License-Identifier: Apache-2.0
"""Generate an image with OpenMOSS-Team/MOSS-Image-SFT or OpenMOSS-Team/MOSS-Image-Base."""

import argparse

from fastvideo import VideoGenerator
from fastvideo.api import EngineConfig, GeneratorConfig, OffloadConfig, ParallelismConfig, PipelineSelection
from fastvideo.pipelines.basic.moss_image.presets import CANVASES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="OpenMOSS-Team/MOSS-Image-SFT")
    parser.add_argument("--prompt", default="A blue kingfisher perched on a reed above a quiet pond at dawn.")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--aspect-ratio", choices=CANVASES, default="1:1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slg-layers", type=int, nargs="*", default=[22],
                        help="Zero-based blocks to skip for the negative prompt. Pass no indices for plain CFG.")
    parser.add_argument("--slg-start-step", type=int, default=0)
    parser.add_argument("--output", default="outputs/moss_image/image.png")
    args = parser.parse_args()
    width, height = CANVASES[args.aspect_ratio]
    generator = VideoGenerator.from_config(
        GeneratorConfig(
            model_path=args.model_path,
            engine=EngineConfig(
                num_gpus=1,
                disable_autocast=True,
                parallelism=ParallelismConfig(tp_size=1, sp_size=1),
                offload=OffloadConfig(dit=True, dit_layerwise=True, text_encoder=True, vae=True),
            ),
            pipeline=PipelineSelection(
                workload_type="t2i",
                experimental={"slg_layers": tuple(args.slg_layers), "slg_start_step": args.slg_start_step},
            ),
        ))
    try:
        # Leave steps, guidance and prompt length to the checkpoint's registered preset.
        generator.generate({
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "sampling": {"width": width, "height": height, "seed": args.seed},
            "output": {"output_path": args.output, "save_video": True, "return_frames": False},
        })
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
