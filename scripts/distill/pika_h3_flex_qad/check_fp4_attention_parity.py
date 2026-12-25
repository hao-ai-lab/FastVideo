# SPDX-License-Identifier: Apache-2.0
"""Parity of the dense FP4 attention emulator (QAD training) with FlashAttention-4 NVFP4 (deployment).

With ``--qk-transform`` both sides precondition Q/K first (the emulator through ``qk_transform=``, the deployed
``FlashAttentionImpl._forward_nvfp4`` through the ``nvfp4_qk_transform`` impl arg). Both should compute Q/K in NVFP4
(per-16 E4M3 block scales, unit global scale) with P and V in BF16. Reports the relative L2 distance of the emulator
to the FA4 NVFP4 kernel next to the FP4-vs-BF16 distance: the emulator is a faithful training target when the first
is a small fraction of the second. Needs a Blackwell GPU with FA4 FP4.

    python scripts/distill/pika_h3_flex_qad/check_fp4_attention_parity.py --seq-len 8269 --heads 14 \\
        --qk-transform smooth_k+hadamard
"""
from __future__ import annotations

import argparse

import torch


def _rel_l2(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq-len", type=int, default=8269, help="not a multiple of 128 on purpose")
    parser.add_argument("--heads", type=int, default=14)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--qk-transform", default="none", help="none, smooth_k, hadamard or smooth_k+hadamard")
    parser.add_argument("--k-bias", type=float, default=4.0, help="per-channel K offset that smooth_k removes")
    parser.add_argument("--outlier-scale", type=float, default=8.0, help="scale of a few outlier K channels")
    args = parser.parse_args()

    from fastvideo.attention.backends import flash_attn as fa
    from fastvideo.attention.backends.fp4_dense_qat import FP4DenseAttention
    from fastvideo.attention.backends.fp4_vsa_qat import FP4AttentionNumerics
    from fastvideo.attention.utils.nvfp4_qk_precondition import parse_qk_transform

    torch.manual_seed(0)
    q, k, v = (torch.randn((1, args.seq_len, args.heads, args.dim), device="cuda", dtype=torch.bfloat16) for _ in range(3))
    k[..., :4] *= args.outlier_scale
    k += args.k_bias * torch.randn((1, 1, args.heads, args.dim), device="cuda", dtype=torch.bfloat16)

    scale = args.dim**-0.5
    fa_impl = fa.FlashAttentionImpl(
        num_heads=args.heads,
        head_size=args.dim,
        causal=False,
        softmax_scale=scale,
        num_kv_heads=args.heads,
        nvfp4_fa4=True,
        nvfp4_qk_transform=args.qk_transform,
    )
    out_fa4 = fa_impl._forward_nvfp4(q, k, v)
    out_bf16 = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    ).transpose(1, 2)
    out_emu = FP4DenseAttention(
        FP4AttentionNumerics(quantize=True, quantize_pv=False),
        qk_transform=parse_qk_transform(args.qk_transform),
    )(q, k, v, None)

    d_fp4 = _rel_l2(out_fa4, out_bf16)
    d_emu = _rel_l2(out_emu, out_fa4)
    passed = d_emu <= 0.1 * d_fp4
    print(f"qk_transform={args.qk_transform} k_bias={args.k_bias} outlier_scale={args.outlier_scale}")
    print(f"FA4 NVFP4 vs BF16 attention: rel L2 {d_fp4:.5f}")
    print(f"emulator  vs BF16 attention: rel L2 {_rel_l2(out_emu, out_bf16):.5f}")
    print(f"emulator  vs FA4 NVFP4:      rel L2 {d_emu:.5f}  max |diff| {float((out_emu.float() - out_fa4.float()).abs().max()):.4e}")
    print(f"PARITY {'OK' if passed else 'MISMATCH'}: emulator-to-kernel distance is {d_emu / max(d_fp4, 1e-12):.1%} of the FP4 quantization error")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
