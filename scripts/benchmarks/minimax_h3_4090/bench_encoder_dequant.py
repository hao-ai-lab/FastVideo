from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import torch

_SHAPES = ((8192, 8192), (25600, 8192), (8192, 25600))
_GIB = float(1 << 30)


def _time_kernel(fn, packed: torch.Tensor, scales: torch.Tensor, gscale: float) -> dict[str, float]:
    for _ in range(3):
        fn(packed, scales, gscale)
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    for _ in range(10):
        fn(packed, scales, gscale)
    ev1.record()
    ev1.synchronize()
    wall_ms = (time.perf_counter() - t0) * 100.0
    return {
        "gpu_ms": ev0.elapsed_time(ev1) / 10.0,
        "wall_ms": wall_ms,
        "peak_extra_gib": (torch.cuda.max_memory_allocated() - base_mem) / _GIB,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ns = ap.parse_args()

    from fastvideo.layers.quantization.nvfp4_dequant import dequantize_nvfp4_cuda
    from fastvideo.models.encoders.minimax_h3_checkpoint_nvfp4 import dequantize_serialized_nvfp4

    gscale = float(torch.tensor(317.224, dtype=torch.float32))
    torch.manual_seed(63)
    results = []
    for n, k in _SHAPES:
        packed = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        scales = torch.randint(0, 127, (n, k // 16), device="cuda", dtype=torch.uint8)
        ref = dequantize_serialized_nvfp4(packed, scales, gscale)
        opt = dequantize_nvfp4_cuda(packed, scales, gscale)
        torch.testing.assert_close(opt, ref, rtol=0, atol=0)
        del ref, opt

        t_ref = _time_kernel(dequantize_serialized_nvfp4, packed, scales, gscale)
        t_opt = _time_kernel(dequantize_nvfp4_cuda, packed, scales, gscale)
        entry = {"n": n, "k": k, "bf16_exact": True, "torch": t_ref, "fused": t_opt, "speedup": t_ref["gpu_ms"] / t_opt["gpu_ms"]}
        print(json.dumps(entry), flush=True)
        results.append(entry)
        del packed, scales

    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "source_commit": os.environ.get("FASTVIDEO_SOURCE_COMMIT"),
        "global_scale": gscale,
        "rows": results,
    }
    ns.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
