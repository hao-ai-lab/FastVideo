"""DGX Spark (GB10) reproduction benchmark for the performance guide.

Reproduces the two headline claims in
``docs/getting_started/installation/spark_performance.md`` on your own GB10:

  1. A distilled few-step model is usable (~30 s/video) and **decode-bound** on
     the Spark's unified LPDDR5X memory.
  2. bf16 VAE decode is essentially lossless (MS-SSIM ~1.0 vs fp32) and modestly
     faster — which is why FastVideo already defaults Wan's *decode* to bf16.

Two parts, both in-process so they control for the Spark's run-to-run variance:

  A. **Generation timing** — loads a distilled model once, generates ``--runs``
     videos back-to-back (after ``--warmup``), reports the *median* generation
     time. Set ``FASTVIDEO_STAGE_LOGGING=1`` to also see the per-stage
     (denoise / VAE decode / text-encode) split that shows the decode bottleneck.

  B. **Decode precision A/B** — decodes ONE fixed latent fp32-vs-bf16 in the same
     process and reports MS-SSIM + speedup. This isolates the decode delta with
     no denoise non-determinism and no video-codec noise.

**Why median, not a single run:** on the GB10 a 3-step generation is dominated by
one-time per-process startup (Triton autotune, allocator warmup) that never
amortizes over so few steps, so single-run totals wobble ~±30%. Always compare
few-step levers back-to-back / as medians, never as two separate single runs.

Run it safely on a shared box (see the best-practices note in the perf guide):

    FASTVIDEO_STAGE_LOGGING=1 nice -n 19 nohup \
        python examples/inference/optimizations/spark_benchmark.py > spark_bench.log 2>&1 &
    tail -f spark_bench.log

Knobs (flags or env): --model, --runs (3), --warmup (1), --steps (3),
--frames (81), --height (448), --width (832), --seed (42), --out, --skip-gen,
--skip-decode.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch


def _log(msg: str) -> None:
    print(f"[spark-bench] {msg}", flush=True)


def _run_generation_bench(ns: argparse.Namespace) -> None:
    from fastvideo import VideoGenerator
    from fastvideo.api.sampling_param import SamplingParam

    os.environ.setdefault("FASTVIDEO_ATTENTION_BACKEND", "VIDEO_SPARSE_ATTN")
    _log(f"loading {ns.model} ...")
    t_load = time.perf_counter()
    gen = VideoGenerator.from_pretrained(
        ns.model,
        num_gpus=1,
        use_fsdp_inference=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        VSA_sparsity=0.8,
    )
    _log(f"model loaded in {time.perf_counter() - t_load:.1f}s")

    sp = SamplingParam.from_pretrained(ns.model)
    sp.num_frames, sp.height, sp.width = ns.frames, ns.height, ns.width
    sp.num_inference_steps, sp.seed = ns.steps, ns.seed
    prompt = (
        "A curious raccoon peers through a vibrant field of yellow sunflowers, "
        "its eyes wide with interest. Soft natural light, warm cheerful tones, "
        "mid-shot, cinematic."
    )

    def _one() -> tuple[float, float | None]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = gen.generate_video(prompt, output_path=ns.out, save_video=True, sampling_param=sp)
        torch.cuda.synchronize()
        is_dict = isinstance(out, dict)
        elapsed = (out.get("generation_time") if is_dict else None) or (time.perf_counter() - t0)
        peak_mb = out.get("peak_memory_mb") if is_dict else None
        return elapsed, peak_mb

    try:
        for _ in range(ns.warmup):
            _one()
        durations: list[float] = []
        mem_peaks: list[float] = []
        for idx in range(ns.runs):
            dt, pk = _one()
            durations.append(dt)
            if pk:
                mem_peaks.append(pk)
            _log(f"gen run {idx + 1}/{ns.runs}: {dt:.2f}s")
        med = statistics.median(durations)
        _log(f"median generation time over {ns.runs} runs ({ns.warmup} warmup, {ns.steps} steps): {med:.2f}s")
        if mem_peaks:
            hi = max(mem_peaks)
            _log(f"peak GPU memory (worker, reported by pipeline): {hi:.0f} MB = {hi / 1024:.1f} GB")
        else:
            _log("peak GPU memory: not reported by this pipeline build")
        _log("set FASTVIDEO_STAGE_LOGGING=1 to see the denoise / decode / text split.")
    finally:
        gen.shutdown()


def _run_decode_bench(ns: argparse.Namespace) -> None:
    try:
        from diffusers import AutoencoderKLWan
        from torchmetrics.functional import multiscale_structural_similarity_index_measure as ms_ssim
    except ImportError as exc:
        _log(f"skipping decode A/B (missing dependency: {exc}); `uv pip install torchmetrics` to enable it.")
        return

    vae = AutoencoderKLWan.from_pretrained(ns.model, subfolder="vae", torch_dtype=torch.float32).to("cuda").eval()
    latent = torch.randn(1, 16, (ns.frames - 1) // 4 + 1, ns.height // 8, ns.width // 8, device="cuda")

    def _dec(use_bf16: bool) -> tuple[torch.Tensor, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            vid = vae.decode(latent, return_dict=False)[0]
        torch.cuda.synchronize()
        return vid.float(), time.perf_counter() - t0

    def _to_tchw(x: torch.Tensor) -> torch.Tensor:
        return ((x.clamp(-1, 1) + 1) * 0.5)[0].permute(1, 0, 2, 3).contiguous()

    _dec(False)
    _dec(True)
    y32, t32 = _dec(False)
    y16, t16 = _dec(True)
    score = ms_ssim(_to_tchw(y16), _to_tchw(y32), data_range=1.0).item()
    _log(f"fp32 decode : {t32 * 1000:8.1f} ms")
    _log(f"bf16 decode : {t16 * 1000:8.1f} ms   ({t32 / t16:.2f}x faster)")
    _log(f"MS-SSIM(bf16, fp32) on identical latent: {score:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="FastVideo/FastWan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="spark_bench_samples")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    ns = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (run this on the GB10).")
    cc = torch.cuda.get_device_capability()
    _log(f"{torch.cuda.get_device_name()} (cc {cc[0]}.{cc[1]}), torch {torch.__version__}")
    if not ns.skip_gen:
        _run_generation_bench(ns)
    if not ns.skip_decode:
        _run_decode_bench(ns)


if __name__ == "__main__":
    main()
