# SPDX-License-Identifier: Apache-2.0
"""Benchmark generate-fewer-frames plus MLX RIFE interpolation.

This script keeps the video diffusion path delegated to
``fastvideo.benchmarks.mlx_fastwan_bench._generate_cell``. It only orchestrates
two frame-count cells and the postprocess interpolation step.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np

from fastvideo.benchmarks.mlx_fastwan_bench import (
    _apply_runtime_limits,
    _diffusion_inputs,
    _encode_prompt,
    _generate_cell,
    _ms_ssim,
)
from fastvideo.mlx_runtime.rife_interp import RIFEBackendError, interpolate, load_model
from fastvideo.mlx_runtime.memory import add_memory_limit_args

FOX_PROMPT = "A fox runs through a misty pine forest, leaves kicking up behind it."
DEFAULT_MODEL_ROOT = Path("/Users/aryank/models/qad_int8_v2")


def _read_video(path: Path) -> list[np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    frames = [np.asarray(frame[:, :, :3], dtype=np.uint8) for frame in imageio.mimread(path)]
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return frames


def _write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    if not frames:
        raise ValueError("Cannot write an empty frame list")
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, macro_block_size=1, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame, dtype=np.uint8))


def _copy_video(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def _generate(args, num_frames: int):
    import mlx.core as mx

    transformer_dir = args.model_root / "transformer"
    if not (transformer_dir / "config.json").is_file():
        raise SystemExit(f"Missing DiT config: {transformer_dir / 'config.json'}")
    if not (transformer_dir / "diffusion_pytorch_model.safetensors").is_file():
        raise SystemExit(f"Missing DiT checkpoint: {transformer_dir / 'diffusion_pytorch_model.safetensors'}")
    inputs = _diffusion_inputs(args, num_frames)
    if not inputs["timesteps"]:
        raise SystemExit("No DMD timesteps parsed from --dmd-denoising-steps")
    encoder_hidden_states = _encode_prompt(args, args.prompt, mx)

    cell_args = SimpleNamespace(
        **vars(args),
        num_frames=num_frames,
        benchmark_preset="metalfx-rife",
        current_prompt_id=f"fox-{num_frames}f",
        current_prompt=args.prompt,
    )
    print(f"=== generate: {num_frames} frames ({(num_frames - 1) // 4 + 1} latent frames) ===", flush=True)
    return _generate_cell(
        args=cell_args,
        mode=args.mode,
        decoder=args.decoder,
        encoder_hidden_states=encoder_hidden_states,
        **inputs,
    )


def _relative_to_output(path: Path, output_dir: Path) -> str:
    try:
        return str(path.relative_to(output_dir))
    except ValueError:
        return str(path)


def _write_report(args, result: dict) -> Path:
    report_path = args.output_dir / "metalfx_rife_report.md"
    table_lines = [
        "| path | denoise_s | decode_s | gen_total_s | rife_s | net_s | speedup_vs_81 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["speed_rows"]:
        table_lines.append(
            "| {path} | {denoise_s:.3f} | {decode_s:.3f} | {gen_total_s:.3f} | {rife_s:.3f} | {net_s:.3f} | {speedup_vs_81:.3f}x |"
            .format(**row))
    text = f"""# MetalFX/RIFE Generate-Fewer-Frames Benchmark Run

Prompt: {args.prompt}

Resolution: {args.height}x{args.width}, fps={args.fps}, mode={args.mode}, decoder={args.decoder}

| metric | value |
| --- | ---: |
| reconstruction_ms_ssim | {result['reconstruction_ms_ssim']:.6f} |
| reference_frames | {result['reference_frames']} |
| reduced_frames | {result['reduced_frames']} |
| interpolated_frames | {result['interpolated_frames']} |

{chr(10).join(table_lines)}

Videos:

- reference: `{result['videos']['reference']}`
- reference drop-41 RIFE reconstruction: `{result['videos']['drop41_rife81']}`
- generated 41 RIFE to 81: `{result['videos']['generated41_rife81']}`
- generated 41 direct: `{result['videos']['generated41']}`

Raw metrics are in `{_relative_to_output(args.output_dir / 'metrics.json', args.output_dir)}`.
"""
    report_path.write_text(text)
    return report_path


def _speed_row(path: str, denoise_s: float, decode_s: float, rife_s: float, baseline_s: float) -> dict:
    gen_total_s = denoise_s + decode_s
    net_s = gen_total_s + rife_s
    return {
        "path": path,
        "denoise_s": denoise_s,
        "decode_s": decode_s,
        "gen_total_s": gen_total_s,
        "rife_s": rife_s,
        "net_s": net_s,
        "speedup_vs_81": baseline_s / net_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 41-frame generation plus MLX RIFE interpolation vs 81-frame generation.")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--prompt", default=FOX_PROMPT)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--reference-frames", type=int, default=81)
    parser.add_argument("--reduced-frames", type=int, default=41)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--mode", default="int8", choices=("fp16", "bf16", "int8", "int4", "mxfp8", "mxfp4", "nvfp4"))
    parser.add_argument("--decoder", default="taehv", choices=("taehv", "wan-vae"))
    parser.add_argument("--dmd-denoising-steps", default="1000,757,522")
    parser.add_argument("--flow-shift", type=float, default=8.0)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--torch-device", default="auto")
    parser.add_argument("--torch-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--output-dir", type=Path, default=Path("bench/metalfx_rife"))
    parser.add_argument("--mlx-checkpoint-cache", type=Path, default=None)
    parser.add_argument("--compile", action="store_true", help="Enable FASTVIDEO_MLX_COMPILE=1 for DiT denoise.")
    parser.add_argument("--rife-scale", type=float, default=1.0)
    parser.add_argument("--taehv-source-path", type=Path, default=None)
    parser.add_argument("--taehv-checkpoint-path", type=Path, default=None)
    parser.add_argument("--taehv-parallel", action="store_true")
    add_memory_limit_args(parser)
    args = parser.parse_args()

    if args.reference_frames != (args.reduced_frames - 1) * 2 + 1:
        raise SystemExit(
            "--reference-frames must equal (--reduced-frames - 1) * 2 + 1 for the default every-other-frame test")
    if args.compile:
        os.environ["FASTVIDEO_MLX_COMPILE"] = "1"

    args.model_root = args.model_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mlx_checkpoint_cache is None:
        args.mlx_checkpoint_cache = args.output_dir / "mlx_checkpoint_cache"
    else:
        args.mlx_checkpoint_cache = args.mlx_checkpoint_cache.expanduser().resolve()

    import mlx.core as mx

    runtime_limits = _apply_runtime_limits(args, mx)

    reference_cell = _generate(args, args.reference_frames)
    reduced_cell = _generate(args, args.reduced_frames)

    reference_video = _copy_video(reference_cell.video_path, args.output_dir / "fox_reference_81.mp4")
    generated41_video = _copy_video(reduced_cell.video_path, args.output_dir / "fox_generated_41.mp4")

    reference_frames = _read_video(reference_video)
    dropped_reference_frames = reference_frames[::2]
    if len(dropped_reference_frames) != args.reduced_frames:
        raise RuntimeError(f"Expected {args.reduced_frames} dropped frames, got {len(dropped_reference_frames)}")

    try:
        rife_model = load_model("4.25")
    except RIFEBackendError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve exact backend failure.
        raise RIFEBackendError(f"Unexpected RIFE load failure: {exc}") from exc

    print("=== RIFE reconstruction: drop every other reference frame, 41 -> 81 ===", flush=True)
    start = time.perf_counter()
    reconstructed_frames = interpolate(dropped_reference_frames, factor=2, model=rife_model, scale=args.rife_scale)
    recon_rife_s = time.perf_counter() - start
    reconstructed_video = args.output_dir / "fox_reference_drop41_rife81.mp4"
    _write_video(reconstructed_video, reconstructed_frames, args.fps)
    reconstruction_ms_ssim = _ms_ssim(reference_video, reconstructed_video, required=True)
    if reconstruction_ms_ssim is None:
        raise RuntimeError("MS-SSIM returned None for reconstruction comparison")

    print("=== RIFE actual reduced path: generated 41 -> 81 ===", flush=True)
    generated41_frames = _read_video(generated41_video)
    start = time.perf_counter()
    generated41_rife_frames = interpolate(generated41_frames, factor=2, model=rife_model, scale=args.rife_scale)
    generated41_rife_s = time.perf_counter() - start
    generated41_rife_video = args.output_dir / "fox_generated41_rife81.mp4"
    _write_video(generated41_rife_video, generated41_rife_frames, args.fps)

    denoise_81, decode_81 = (float(reference_cell.metrics[key]) for key in ("denoise_s", "decode_s"))
    denoise_41, decode_41 = (float(reduced_cell.metrics[key]) for key in ("denoise_s", "decode_s"))
    speed_rows = [
        _speed_row("generate_81", denoise_81, decode_81, 0.0, denoise_81 + decode_81),
        _speed_row("generate_41_plus_rife81_denoise_only", denoise_41, 0.0, generated41_rife_s, denoise_81),
        _speed_row("generate_41_plus_rife81_decode_included", denoise_41, decode_41, generated41_rife_s,
                   denoise_81 + decode_81),
    ]
    videos = {
        "reference": _relative_to_output(reference_video, args.output_dir),
        "drop41_rife81": _relative_to_output(reconstructed_video, args.output_dir),
        "generated41": _relative_to_output(generated41_video, args.output_dir),
        "generated41_rife81": _relative_to_output(generated41_rife_video, args.output_dir),
    }
    rife_impl = "rife-mlx vendored at fastvideo/third_party/rife_mlx, weights mlx-community/RIFE-4.25"
    result = {
        "prompt": args.prompt,
        "model_root": str(args.model_root),
        "rife_impl": rife_impl,
        "runtime_limits": runtime_limits,
        "reference_frames": len(reference_frames),
        "reduced_frames": len(generated41_frames),
        "interpolated_frames": len(generated41_rife_frames),
        "reconstruction_ms_ssim": reconstruction_ms_ssim,
        "reconstruction_rife_s": recon_rife_s,
        "generated41_rife_s": generated41_rife_s,
        "reference_metrics": reference_cell.metrics,
        "reduced_metrics": reduced_cell.metrics,
        "speed_rows": speed_rows,
        "videos": videos,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2))
    report_path = _write_report(args, result)

    print(json.dumps(result["speed_rows"], indent=2))
    print(f"reconstruction_ms_ssim={reconstruction_ms_ssim:.6f}")
    print(f"wrote {metrics_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
