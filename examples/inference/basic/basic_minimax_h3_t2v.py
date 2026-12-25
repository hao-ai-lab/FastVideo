# SPDX-License-Identifier: Apache-2.0
"""Generate video and audio from text with MiniMax H3."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from fastvideo import VideoGenerator
from fastvideo.api import (
    CompileConfig,
    EngineConfig,
    GenerationRequest,
    GeneratorConfig,
    OffloadConfig,
    OutputConfig,
    ParallelismConfig,
    PipelineSelection,
    SamplingConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add, toggle = parser.add_argument, argparse.BooleanOptionalAction
    add("--model-path", default="MiniMaxAI/MiniMax-H3")
    # Rank-reduced AdaLN checkpoint (-39% params, -23 GiB VRAM): pass
    #   --model-path noctuashap/MiniMax-H3-pruned-r16
    # (or a local dir produced by
    #   scripts/checkpoint_conversion/convert_minimax_h3_adaln_rank.py).
    # adaln_rank is read from the checkpoint config; no other flags needed.
    # Rank-reduced checkpoints are inference-only: training needs the
    # full-rank release.
    add("--prompt", required=True)
    add("--output", default="outputs/minimax_h3_t2v")
    add("--height", type=int, default=768)
    add("--width", type=int, default=1344)
    add("--num-frames", type=int, default=124)
    add("--steps", type=int, default=50)
    add("--seed", type=int, default=0)
    add("--num-gpus", type=int, default=4)
    add("--execution-backend", choices=("mp", "uni", "ray"), default=None,
        help="mp for one node; ray for a Ray cluster (two DGX Sparks). Default: ray when RAY_ADDRESS is set, "
        "otherwise mp")
    add("--torch-compile", action="store_true", help="torch.compile the DiT transformer path")
    add("--compile-vae", action=toggle, default=True,
        help="compile the video VAE decoder independently of the DiT (on by default; the Spark lazy-load path needs "
        "this registered before first materialize)")
    add("--compile-mode", default=None, help='torch.compile mode, e.g. "reduce-overhead" for CUDA graphs')
    add("--inference-torch-compile", action="store_true",
        help="regional fullgraph torch.compile of each DiT block after load (the #1718 training-port semantics: no "
        "kwargs; fullgraph + emulate_precision_casts injected). First generation pays the inductor JIT (~1-2 min); "
        "use --repeats >= 2 and time the last repeat. FASTVIDEO_INFERENCE_TORCH_COMPILE=1 is equivalent")
    add("--lazy-module-load", action=toggle, default=None,
        help="load each heavy component on first use and free it after the last stage that needs it, so peak memory "
        "is the largest overlapping set instead of the sum of every component. Omit for auto (on for unified-memory "
        "devices such as GB10; off on discrete GPUs). Costs a reload per generation; pass --no-lazy-module-load to "
        "keep every component resident")
    add("--repeats", type=int, default=1,
        help="generate N times; with --torch-compile the first run pays compilation, so steady-state is the last "
        "repeat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Boot-time run configuration folded into FastVideoArgs (the same
    # experimental-dict route basic_fasth3.py uses for the VSA knobs).
    experimental = {"inference_torch_compile": True} if args.inference_torch_compile else {}
    execution_backend = args.execution_backend or ("ray" if os.environ.get("RAY_ADDRESS") else "mp")
    generator = VideoGenerator.from_config(
        GeneratorConfig(
            model_path=args.model_path,
            pipeline=PipelineSelection(experimental=experimental),
            engine=EngineConfig(
                num_gpus=args.num_gpus,
                execution_backend=execution_backend,
                use_fsdp_inference=args.num_gpus > 1,
                parallelism=ParallelismConfig(tp_size=1, sp_size=args.num_gpus),
                offload=OffloadConfig(dit=False, dit_layerwise=False, text_encoder=True, vae=True, pin_cpu_memory=False,
                                      lazy_module_load=args.lazy_module_load),
                compile=CompileConfig(enabled=args.torch_compile, mode=args.compile_mode, vae_enabled=args.compile_vae),
            ),
        ))
    try:
        request = GenerationRequest(
            prompt=args.prompt,
            negative_prompt="",
            sampling=SamplingConfig(height=args.height, width=args.width, num_frames=args.num_frames, fps=24,
                                    num_inference_steps=args.steps, guidance_scale=1.0, batch_cfg=False,
                                    seed=args.seed),
            output=OutputConfig(output_path=str(output_dir / "minimax_h3_t2v.mp4"), save_video=True,
                                return_frames=False),
        )
        for repeat in range(max(1, args.repeats)):
            result = generator.generate(request)
            if repeat == 0:
                print(f"Output written to: {result.video_path}")
            if result.generation_time is not None:
                # machine-readable: benchmark harnesses parse this line to separate
                # generation from model-load time (last occurrence = steady state)
                print(f"Generation time: {result.generation_time:.2f}s")
            # Worker-lifetime allocator high-water mark: torch never resets it
            # between generations, so it includes model load and every prior run.
            if result.peak_memory_mb is not None:
                print(f"Peak memory: {result.peak_memory_mb:.1f} MB")
    finally:
        generator.shutdown()


if __name__ == "__main__":
    main()
