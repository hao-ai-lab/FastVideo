# SPDX-License-Identifier: Apache-2.0
"""Compare H3 decoders on saved normalized video rows without rerunning denoise.

The input NPZ must contain a ``video`` array of packed diffusion rows. Geometry
and the DiT manifest must match the generation that produced those rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _swap_usage() -> str:
    return subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()


def _read_cli() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--latents", type=Path, required=True)
    cli.add_argument("--model-root", type=Path, required=True)
    cli.add_argument("--mlx-checkpoint", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--height", type=int, default=480)
    cli.add_argument("--width", type=int, default=832)
    cli.add_argument("--num-frames", type=int, default=124)
    cli.add_argument("--backends", nargs="+", choices=("h3-vae", "taeh3"), default=["h3-vae", "taeh3"])
    cli.add_argument("--taeh3-checkpoint", type=Path)
    cli.add_argument("--taeh3-chunk-size", type=int, default=5)
    cli.add_argument("--vae-dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    cli.add_argument("--repeats", type=int, default=1)
    opts = cli.parse_args()
    if opts.repeats < 1:
        cli.error("--repeats must be positive")
    if opts.output_dir.exists():
        cli.error("--output-dir must be a new directory to preserve previous results")
    return opts


def main() -> None:
    opts = _read_cli()

    import mlx.core as mx
    from fastvideo.mlx_runtime.minimax_h3_pipeline import MiniMaxH3MLXPipeline, _cleanup_mlx
    from fastvideo.mlx_runtime.minimax_h3_taeh3 import ensure_taeh3_checkpoint

    with np.load(opts.latents) as npz:
        packed = npz["video"]
    if not np.isfinite(packed).all():
        raise ValueError("The saved video rows contain non-finite values")

    opts.output_dir.mkdir(parents=True)
    taeh3_ckpt = ensure_taeh3_checkpoint(opts.taeh3_checkpoint) if "taeh3" in opts.backends else None
    summary = {
        "mlx": mx.__version__,
        "platform": platform.platform(),
        "device": mx.device_info(),
        "latents": str(opts.latents.resolve()),
        "latents_sha256": _sha256_file(opts.latents),
        "geometry": [opts.height, opts.width, opts.num_frames],
        "dtype": opts.vae_dtype,
        "chunk_size": opts.taeh3_chunk_size,
        "checkpoint_download_excluded": True,
        "decoder_loading_included": True,
        "trials": [],
    }

    gib = float(1 << 30)
    for rep in range(opts.repeats):
        seq = opts.backends if rep % 2 == 0 else list(reversed(opts.backends))
        for backend in seq:
            pipe = MiniMaxH3MLXPipeline(
                model_root=opts.model_root,
                mlx_dit_checkpoint=opts.mlx_checkpoint,
                video_decode_backend=backend,
                taeh3_checkpoint=taeh3_ckpt if backend == "taeh3" else None,
                taeh3_chunk_size=opts.taeh3_chunk_size,
                vae_dtype=opts.vae_dtype,
            )
            _cleanup_mlx()
            mx.reset_peak_memory()
            swap_pre = _swap_usage()
            t0 = time.perf_counter()
            decoded = pipe.decode_video(packed, height=opts.height, width=opts.width, num_frames=opts.num_frames)
            dur = time.perf_counter() - t0
            row = {
                "repeat": rep,
                "backend": backend,
                "decode_s": dur,
                "shape": list(decoded.shape),
                "peak_active_gib": mx.get_peak_memory() / gib,
                "process_lifetime_rss_peak_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / gib,
                "swap_before": swap_pre,
                "swap_after": _swap_usage(),
            }
            if rep == 0:
                np.save(opts.output_dir / f"{backend}_frames.npy", decoded)
            summary["trials"].append(row)
            (opts.output_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(row), flush=True)
            del decoded, pipe
            _cleanup_mlx()


if __name__ == "__main__":
    main()
