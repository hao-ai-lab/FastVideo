# SPDX-License-Identifier: Apache-2.0
"""Few-step video+audio generation with the DMD2-distilled MiniMax H3 preview.

The default ``all`` profile reproduces the fastest measured FastH3 Preview
recipe on four GB200 GPUs. It runs the checkpoint's native five-point sigma
grid (exactly four DiT forwards), trained VSA policy, Blackwell sparse kernel,
regional fullgraph DiT compile, compiled/parallel video VAE, and inference-only
H3 fusions. One compile warmup is excluded before three measured requests.

Both regional compile and the default fusions can change floating-point
operation order, so ``all`` is a report-only performance profile.
``--profile strict`` disables the H3 fusions but preserves regional compile;
combine it with ``--no-inference-torch-compile`` for the eager strict route.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

from fastvideo import VideoGenerator
from fastvideo.api import (
    CompileConfig,
    ComponentConfig,
    EngineConfig,
    GenerationRequest,
    GeneratorConfig,
    OffloadConfig,
    OutputConfig,
    ParallelismConfig,
    PipelineSelection,
    SamplingConfig,
)
from fastvideo.configs.models.dits.minimax_h3 import MiniMaxH3ArchConfig
from fastvideo.configs.pipelines.minimax_h3_token_reduction import MiniMaxH3TokenReductionSchedule

DEFAULT_MODEL = "FastVideo/FastVideo-Minimax-FastH3-Preview-v0.2"


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    """Build the shared FastH3 preview CLI used by full and LoRA checkpoints."""
    parser = argparse.ArgumentParser(description=description or __doc__)
    add, toggle = parser.add_argument, argparse.BooleanOptionalAction
    add("--model-path", default=DEFAULT_MODEL)
    # The HF repo may require authentication while the MiniMax H3 Community
    # License review completes. A local snapshot can be passed here instead.
    add("--prompt", required=True)
    add("--output", default="outputs/fasth3")
    add("--lazy-module-load", action=toggle, default=None,
        help="load each heavy component on first use and free it after the last stage that needs it, so peak memory "
        "is the largest overlapping set instead of the sum of every component. Omit for auto (on for unified-memory "
        "devices such as GB10; off on discrete GPUs). Costs a reload per generation; pass --no-lazy-module-load to "
        "keep every component resident")
    add("--profile", choices=("all", "strict"), default="all",
        help="all enables the fastest measured, non-parity H3 fusions; strict disables only them")
    add("--height", type=int, default=768)
    add("--width", type=int, default=1344)
    add("--num-frames", type=int, default=124)
    # num_inference_steps counts sigma-GRID POINTS. The distilled schedule is
    # t=1000,750,500,250 -> 0: five points and exactly four DiT forwards.
    add("--steps", type=int, default=5,
        help="sigma-grid points; N points run N-1 DiT forwards (the trained default is 5)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=1000, help="seed reused for every measured request")
    seeds.add_argument("--seeds", type=int, nargs="+",
                       help="ordered seed sweep on one pipeline; repeat the list --repeats times")
    add("--warmup-seed", type=int, default=999)
    add("--repeats", type=int, default=3, help="number of passes over the seed or seed list after warmup")
    add("--text-conditioning-cache-max-bytes", type=int, default=0,
        help="CPU tensor-byte budget for single-rank T2VA text reuse; 0 disables the cache")
    add("--warmup", action=toggle, default=True, help="run one excluded request before timing")
    add("--num-gpus", type=int, default=4)
    add("--execution-backend", choices=("mp", "uni", "ray"), default=None,
        help="mp for one node; ray for a Ray cluster (two DGX Sparks). Default: ray when RAY_ADDRESS is set, "
        "otherwise mp")
    add("--vsa-sparsity", type=float, default=0.9,
        help="run-level VSA sparsity in [0, 1); 0.9 is the checkpoint's trained policy")
    add("--vsa-tile-size", type=int, choices=(64, 256), default=64,
        help="VSA-H3 tile size; 64 is the checkpoint's trained and measured geometry")
    add("--vsa-kernel", choices=("triton", "ptx_blackwell", "tk", "sm100a"), default="ptx_blackwell",
        help="tile-64 sparse kernel; ptx_blackwell requires a compatible fastvideo-kernel build; tk keeps the "
        "ptx_blackwell route off and requires the ThunderKittens sm_90a extension, which fastvideo-kernel already "
        "picks on sm_90 whenever it is built")
    add("--fa4", action=toggle, default=True, help="use FA4 for eligible non-VSA attention paths")
    add("--text-encoder-weights", default=None,
        help="separate text-encoder checkpoint, e.g. the block-FP8 encoder written by "
        "scripts/checkpoint_conversion/quantize_minimax_h3_text_encoder_fp8.py")
    add("--offload-text-encoder", action=toggle, default=True,
        help="offload the text encoder between requests (disable to keep it resident)")
    add("--offload-vae", action=toggle, default=True,
        help="offload the VAE between requests (disable to keep it resident)")
    add("--h3-fusions", action=toggle, default=None,
        help="override the profile's H3 fusion policy (changes model numerics when enabled)")
    add("--compile-vae", action=toggle, default=True, help="compile the video VAE decoder independently of the DiT")
    add("--parallel-vae", action=toggle, default=True,
        help="round-robin VAE temporal chunks across sequence-parallel ranks")
    add("--h3-sequential-load", action=toggle, default=None,
        help="encode with Qwen3-VL, release it, then load DiT/VAEs. Default auto: on for unified-memory devices "
        "(GB10), off on discrete GPUs")
    add("--video-decode-backend", choices=("h3-vae", "taeh3"), default="h3-vae",
        help="h3-vae is the full MiniMax VAE; taeh3 is the fast approximate preview decoder")
    add("--taeh3-checkpoint", default=None, help="local taeh3.safetensors; unset uses the pinned cache")
    add("--replicated-dit", action=toggle, default=True, help="replicate DiT weights instead of FSDP-sharding them")
    add("--pin-cpu-memory", action=toggle, default=True, help="pin CPU-offloaded text-encoder and VAE weights")
    add("--torch-compile", action=toggle, default=False,
        help="compile the whole DiT path (off in the fastest FastH3 profile)")
    add("--inference-torch-compile", action=toggle, default=True,
        help="regionally compile DiT blocks (enabled in the fastest FastH3 profile)")
    add("--ulysses-a2a", choices=("off", "auto"), default="off",
        help="sequence-parallel all-to-all route; off reproduces the fastest FastH3 profile, while auto opts into the "
        "fused NVLink kernel when the installed kernel package supports it")
    add("--compile-mode", default=None,
        help='whole-DiT torch.compile mode, e.g. "reduce-overhead"; requires --no-inference-torch-compile')
    add("--token-reduction", action="store_true",
        help="training-free speed mode after antirez/h3.c: pair horizontally adjacent generated-video tokens inside "
        "the middle DiT blocks; faster, but can change composition")
    add("--token-reduction-blocks", default=None, metavar="BEGIN:END", help="blocks that run reduced (default 4:30)")
    add("--token-reduction-early", default=None, metavar="STEPS:END",
        help="for the first STEPS forwards, reduce up to block END instead (default 4:40; 0:0 disables)")
    add("--token-reduction-scale", type=float, default=None,
        help="scale of the update each paired token gets from its pair (default 1.0); unpaired tokens, such as the "
        "last column of an odd-width video, take the full update as in h3.c")
    return parser


def token_reduction_options(args: argparse.Namespace) -> dict[str, object] | None:
    """``h3_token_reduction`` options from the command line, or None when it is off."""
    if not getattr(args, "token_reduction", False):
        return None
    options: dict[str, object] = {"enabled": True}
    for name, key in (("blocks", "blocks"), ("early", "early"), ("scale", "update_scale")):
        value = getattr(args, f"token_reduction_{name}")
        if value is not None:
            options[key] = value
    return options


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    tuning = (args.token_reduction_blocks, args.token_reduction_early, args.token_reduction_scale)
    if not args.token_reduction and any(value is not None for value in tuning):
        parser.error("--token-reduction-blocks/-early/-scale need --token-reduction")
    if args.token_reduction:
        # Reject malformed values and intervals past H3's 50 blocks before any download; the
        # transformer loader checks a shallower checkpoint, such as FastH3 Trim, against its own depth.
        try:
            MiniMaxH3TokenReductionSchedule.from_options(token_reduction_options(args) or {},
                                                         num_blocks=MiniMaxH3ArchConfig().num_layers)
        except ValueError as error:
            parser.error(str(error))
    if args.num_gpus < 1:
        parser.error("--num-gpus must be at least 1")
    if args.text_conditioning_cache_max_bytes < 0:
        parser.error("--text-conditioning-cache-max-bytes must be non-negative")
    if args.text_conditioning_cache_max_bytes and args.num_gpus != 1:
        parser.error("--text-conditioning-cache-max-bytes requires --num-gpus 1")
    if not 0.0 <= args.vsa_sparsity < 1.0:
        parser.error("--vsa-sparsity must be in [0, 1)")
    if args.compile_mode is not None and args.inference_torch_compile:
        parser.error("--compile-mode cannot be combined with regional compile; pass --no-inference-torch-compile")
    if args.vsa_kernel == "sm100a":
        warnings.warn("--vsa-kernel sm100a is deprecated; use --vsa-kernel ptx_blackwell", FutureWarning, stacklevel=2)
        args.vsa_kernel = "ptx_blackwell"
    return args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    return validate_args(parser, parser.parse_args(argv))


def _uses_vsa(args: argparse.Namespace) -> bool:
    """Full FastH3 checkpoints use VSA; LoRA previews may select dense attention."""
    return bool(getattr(args, "vsa", True))


def _h3_fusions_enabled(args: argparse.Namespace) -> bool:
    return args.profile == "all" if args.h3_fusions is None else bool(args.h3_fusions)


def profile_environment(args: argparse.Namespace) -> dict[str, str | None]:
    """Return the complete boot-time environment for this profile.

    ``None`` means the variable must be removed. Values are explicit even for
    disabled features so a shell's inherited experiment settings cannot
    silently change the advertised profile.
    """
    use_vsa = _uses_vsa(args)
    flag = lambda enabled: "1" if enabled else "0"
    return {
        "FASTVIDEO_ATTENTION_BACKEND": "VIDEO_SPARSE_ATTN_H3" if use_vsa else "FLASH_ATTN",
        "FASTVIDEO_VSA_PTX_BLACKWELL": flag(use_vsa and args.vsa_kernel == "ptx_blackwell"),
        "FASTVIDEO_VSA_TK": flag(use_vsa and args.vsa_kernel == "tk"),
        "FASTVIDEO_VSA_CUTEDSL": "0",
        # A non-empty output path enables the diagnostic probe.
        "FASTVIDEO_H3_VSA_PROBE": None,
        "FASTVIDEO_DISABLE_ATTENTION_COMPILE": "0",
        "FASTVIDEO_FA4": flag(args.fa4),
        "FASTVIDEO_NVFP4_FA4": "0",
        "FASTVIDEO_MINIMAX_H3_FA4_PACKED_VARLEN": "0",
        "FASTVIDEO_MINIMAX_H3_FUSIONS": "all" if _h3_fusions_enabled(args) else "0",
        "FASTVIDEO_INFERENCE_TORCH_COMPILE": flag(args.inference_torch_compile),
        "FASTVIDEO_VAE_PARALLEL_DECODE": flag(args.parallel_vae),
        "FASTVIDEO_VAE_PARALLEL_ENCODE": "0",
        "FASTVIDEO_VAE_PARALLEL_DECODE_STRATEGY": "gather",
        "FASTVIDEO_ULYSSES_A2A": args.ulysses_a2a,
        "FASTVIDEO_STAGE_LOGGING": "1",
    }


def configure_environment(args: argparse.Namespace) -> dict[str, str | None]:
    environment = profile_environment(args)
    for name, value in environment.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    return environment


def _fa4_is_installed() -> bool:
    try:
        return importlib.util.find_spec("flash_attn.cute") is not None
    except (ImportError, ModuleNotFoundError):
        return False


def _ptx_blackwell_kernel_is_installed() -> bool:
    try:
        from fastvideo_kernel import block_sparse_attn_ptx_blackwell
    except ImportError:
        return False
    return bool(getattr(block_sparse_attn_ptx_blackwell, "_HAS_VSA_PTX_BLACKWELL", False))


def _sm90_kernel_is_installed() -> bool:
    try:
        from fastvideo_kernel.block_sparse_attn import _get_sm90_ops
    except ImportError:
        return False
    forward, backward = _get_sm90_ops()
    return forward is not None and backward is not None


def validate_profile_dependencies(args: argparse.Namespace) -> None:
    """Fail before model loading when the selected measured route is absent."""
    if args.fa4 and not _fa4_is_installed():
        raise RuntimeError(
            "FastH3's FA4 profile requires the pinned flash-attn-4 package. Install it with "
            "`UV_TORCH_BACKEND=cu130 uv pip install -e \".[fasth3]\"`, or pass --no-fa4.")
    if _uses_vsa(args) and args.vsa_kernel == "ptx_blackwell" and not _ptx_blackwell_kernel_is_installed():
        raise RuntimeError(
            "FastH3's ptx_blackwell profile requires fastvideo-kernel 0.3.4 built with the Blackwell VSA extension. "
            "Install this checkout with `UV_TORCH_BACKEND=cu130 uv pip install -e \".[fasth3]\"` (or run "
            "`cd fastvideo-kernel && ./build.sh`), or pass --vsa-kernel triton.")
    if _uses_vsa(args) and args.vsa_kernel == "tk" and not _sm90_kernel_is_installed():
        raise RuntimeError(
            "FastH3's tk profile requires fastvideo-kernel built with the ThunderKittens sm_90a extension "
            "(`cd fastvideo-kernel && CMAKE_ARGS='-DFASTVIDEO_KERNEL_BUILD_TK=ON' ./build.sh`), or pass "
            "--vsa-kernel triton.")


def _execution_backend(args: argparse.Namespace) -> str:
    default = "ray" if os.environ.get("RAY_ADDRESS") else "mp"
    return default if args.execution_backend is None else args.execution_backend


def build_generator_config(args: argparse.Namespace) -> GeneratorConfig:
    use_vsa = _uses_vsa(args)
    experimental: dict[str, object] = {
        "attention_backend": "VIDEO_SPARSE_ATTN_H3" if use_vsa else "FLASH_ATTN",
        "inference_torch_compile": args.inference_torch_compile,
        "vae_parallel_decode": args.parallel_vae,
        "vae_parallel_decode_strategy": "gather",
    }
    if args.text_conditioning_cache_max_bytes:
        experimental["text_conditioning_cache_max_bytes"] = args.text_conditioning_cache_max_bytes
    if args.h3_sequential_load is not None:
        experimental["h3_sequential_load"] = args.h3_sequential_load
    if args.video_decode_backend != "h3-vae":
        experimental["video_decode_backend"] = args.video_decode_backend
    if args.taeh3_checkpoint is not None:
        experimental["taeh3_checkpoint"] = args.taeh3_checkpoint
    if use_vsa:
        experimental.update(VSA_sparsity=args.vsa_sparsity, VSA_tile_size=args.vsa_tile_size)
    token_reduction = token_reduction_options(args)
    if token_reduction is not None:
        experimental["h3_token_reduction"] = token_reduction
    return GeneratorConfig(
        model_path=args.model_path,
        pipeline=PipelineSelection(
            components=ComponentConfig(
                lora_path=getattr(args, "lora_path", None),
                lora_strength=float(getattr(args, "lora_strength", 1.0)),
                text_encoder_weights=getattr(args, "text_encoder_weights", None),
            ),
            experimental=experimental,
        ),
        engine=EngineConfig(
            num_gpus=args.num_gpus,
            execution_backend=_execution_backend(args),
            use_fsdp_inference=args.num_gpus > 1 and not args.replicated_dit,
            parallelism=ParallelismConfig(tp_size=1, sp_size=args.num_gpus),
            offload=OffloadConfig(
                dit=False,
                dit_layerwise=False,
                text_encoder=args.offload_text_encoder,
                vae=args.offload_vae,
                pin_cpu_memory=args.pin_cpu_memory,
                lazy_module_load=args.lazy_module_load,
            ),
            compile=CompileConfig(enabled=args.torch_compile, mode=args.compile_mode, vae_enabled=args.compile_vae),
        ),
    )


def build_request(args: argparse.Namespace, output_path: Path, seed: int) -> GenerationRequest:
    return GenerationRequest(
        prompt=args.prompt,
        negative_prompt="",
        sampling=SamplingConfig(
            height=args.height, width=args.width, num_frames=args.num_frames, fps=24, seed=seed,
            # MiniMax-H3 is guidance-distilled; FastH3 inherits that contract.
            num_inference_steps=args.steps, guidance_scale=1.0, batch_cfg=False,
        ),
        output=OutputConfig(output_path=str(output_path), save_video=True, return_frames=False),
    )


def _actual_output_path(result: object, requested: Path) -> Path:
    video_path = getattr(result, "video_path", None)
    return Path(video_path) if video_path else requested


def _denoise_seconds(result: object) -> float | None:
    stages = getattr(getattr(result, "logging_info", None), "stages", None)
    for stage_name, metrics in (stages or {}).items():
        if "denois" in stage_name.lower():
            execution_time = metrics.get("execution_time")
            return float(execution_time) if execution_time is not None else None
    return None


def run(args: argparse.Namespace) -> list[float]:
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = configure_environment(args)
    validate_profile_dependencies(args)

    print(f"Profile: {args.profile} ({'non-parity fusions' if _h3_fusions_enabled(args) else 'fusions off'})")
    print(f"Output directory: {output_dir.resolve()}")
    print("Denoising contract: 5 sigma points = 4 DiT forwards" if args.steps == 5 else
          f"Denoising contract override: {args.steps} sigma points = {args.steps - 1} DiT forwards")
    print("Profile environment: " + " ".join(f"{key}={value if value is not None else '<unset>'}"
                                                  for key, value in environment.items()))
    print(f"Execution backend: {_execution_backend(args)}")
    if args.text_conditioning_cache_max_bytes:
        print(f"Text conditioning cache budget: {args.text_conditioning_cache_max_bytes} CPU tensor bytes")
        if args.warmup:
            print("The excluded warmup also conditions this prompt; use --no-warmup to include the first request.")

    generator = VideoGenerator.from_config(build_generator_config(args))
    measured_wall_times: list[float] = []
    measured_denoise_times: list[float] = []
    try:
        if args.warmup:
            warmup_path = output_dir / "_fasth3_warmup.mp4"
            print(f"[warmup] generating (excluded from timing summary): {warmup_path}")
            started = time.perf_counter()
            warmup_result = generator.generate(build_request(args, warmup_path, args.warmup_seed))
            print(f"[warmup] wall={time.perf_counter() - started:.3f}s (excluded)")
            print(f"Warmup output written to: {_actual_output_path(warmup_result, warmup_path)}")

        seeds = args.seeds or [args.seed]
        request_count = len(seeds) * args.repeats
        for index, seed in enumerate(seeds * args.repeats, start=1):
            seed_suffix = f"_seed_{seed}" if args.seeds else ""
            requested_path = output_dir / f"fasth3_{args.profile}_run_{index:02d}{seed_suffix}.mp4"
            print(f"[measured {index}/{request_count}] seed={seed}, generating: {requested_path}")
            started = time.perf_counter()
            result = generator.generate(build_request(args, requested_path, seed))
            wall = time.perf_counter() - started
            measured_wall_times.append(wall)
            print(f"Output written to: {_actual_output_path(result, requested_path)}")
            print(f"E2E wall time: {wall:.3f}s")
            generation_time = getattr(result, "generation_time", None)
            if generation_time is not None:
                print(f"Generation time: {float(generation_time):.3f}s")
            # Worker-lifetime allocator high-water mark: torch never resets it
            # between generations, so it includes model load and every prior run.
            peak_memory_mb = getattr(result, "peak_memory_mb", None)
            if peak_memory_mb is not None:
                print(f"Peak memory: {float(peak_memory_mb):.1f} MB")
            denoise_time = _denoise_seconds(result)
            if denoise_time is not None:
                measured_denoise_times.append(denoise_time)
                print(f"Denoising time: {denoise_time:.3f}s")

        print(f"Measured E2E wall times (n={len(measured_wall_times)}, warmup excluded): "
              f"{[round(value, 3) for value in measured_wall_times]}")
        print(f"Median E2E wall time: {statistics.median(measured_wall_times):.3f}s")
        if measured_denoise_times:
            print(f"Median denoising time: {statistics.median(measured_denoise_times):.3f}s")
        return measured_wall_times
    finally:
        generator.shutdown()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
