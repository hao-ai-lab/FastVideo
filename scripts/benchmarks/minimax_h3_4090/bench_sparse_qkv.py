from __future__ import annotations

import argparse
import json
import pathlib

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", type=pathlib.Path)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ns = ap.parse_args()

    import triton
    from fastvideo.attention.backends.minimax_h3_sparse_int8 import sparse_sm89_attention
    from fastvideo_kernel.block_sparse_attn import block_sparse_attn

    rows = []
    with torch.inference_mode():
        for pt in sorted(ns.captures.glob("layer-*.pt")):
            blob = torch.load(pt, map_location="cuda", weights_only=True)
            q, k, v, mask, vbs, keep = blob["q"], blob["k"], blob["v"], blob["mask"], blob["vbs"], blob["untile"]
            run_ref = lambda: block_sparse_attn(q, k, v, mask, vbs)[0]
            ref_full = run_ref()
            ref_rows = ref_full.index_select(2, keep).float()
            density = float(mask.float().mean())
            for use_int8 in (True, False):
                run_cand = lambda u=use_int8: sparse_sm89_attention(q, k, v, mask, vbs, int8_qk=u)
                cand_rows = run_cand().index_select(2, keep).float()
                err = cand_rows - ref_rows
                t_ref = triton.testing.do_bench(run_ref)
                t_cand = triton.testing.do_bench(run_cand)
                item = {
                    "capture": pt.name,
                    "shape": list(q.shape),
                    "int8_qk": use_int8,
                    "mask_density": density,
                    "finite": bool(torch.isfinite(cand_rows).all()),
                    "relative_l2": float(err.norm() / ref_rows.norm()),
                    "max_abs": float(err.abs().max()),
                    "cosine": float(torch.nn.functional.cosine_similarity(cand_rows.flatten(), ref_rows.flatten(), dim=0)),
                    "bf16_ms": t_ref,
                    "int8_fp8_ms": t_cand,
                    "speedup": t_ref / t_cand,
                }
                print(json.dumps(item), flush=True)
                rows.append(item)

    if not rows:
        raise RuntimeError("No real Q/K/V captures found")
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "records": rows,
    }
    ns.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
