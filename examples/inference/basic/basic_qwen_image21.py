# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-2.1 generation, editing, references and transparent PNG output."""

import argparse

from fastvideo import VideoGenerator
from fastvideo.api import (
    EngineConfig,
    GenerationRequest,
    GeneratorConfig,
    InputConfig,
    OffloadConfig,
    OutputConfig,
    ParallelismConfig,
    PipelineSelection,
    SamplingConfig,
)


def _build_cli() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-path", default="Qwen/Qwen-Image-2.1")
    cli.add_argument("--revision")
    cli.add_argument("--prompt", default="A red ceramic teapot, isolated on a transparent background.")
    cli.add_argument("--reference", action="append", default=[], help="Ordered reference image; repeat up to ten times")
    cli.add_argument("--negative-prompt", default=None)
    cli.add_argument("--true-cfg-scale", type=float, default=1.0)
    cli.add_argument("--height", type=int, default=1024)
    cli.add_argument("--width", type=int, default=1024)
    cli.add_argument("--reference-resolution", type=int, default=1024)
    cli.add_argument("--steps", type=int, default=40)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--use-kv-cache", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--output", default="outputs/qwen_image21/image.png")
    return cli


def main() -> None:
    cli = _build_cli()
    opts = cli.parse_args()
    if len(opts.reference) > 10:
        cli.error("At most ten ordered reference images are supported")

    cfg = GeneratorConfig(
        model_path=opts.model_path,
        revision=opts.revision,
        engine=EngineConfig(
            num_gpus=1,
            parallelism=ParallelismConfig(tp_size=1, sp_size=1),
            offload=OffloadConfig(dit=True, dit_layerwise=True, text_encoder=True, vae=True, lazy_module_load=True),
        ),
        pipeline=PipelineSelection(
            workload_type="i2i" if opts.reference else "t2i",
            experimental={"reference_resolution": opts.reference_resolution, "use_kv_cache": opts.use_kv_cache},
        ),
    )
    gen = VideoGenerator.from_config(cfg)
    try:
        req = GenerationRequest(
            prompt=opts.prompt,
            negative_prompt=opts.negative_prompt,
            inputs=InputConfig(references=opts.reference or None),
            sampling=SamplingConfig(
                height=opts.height,
                width=opts.width,
                num_frames=1,
                fps=1,
                num_inference_steps=opts.steps,
                guidance_scale=1.0,
                true_cfg_scale=opts.true_cfg_scale,
                seed=opts.seed,
            ),
            output=OutputConfig(output_path=opts.output, save_video=True, return_frames=False),
        )
        gen.generate(req)
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
