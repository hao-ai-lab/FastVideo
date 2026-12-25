"""NVFP4 QAD inference example.

Runs FastWan-QAD-1.3B (a distilled Wan2.1-T2V-1.3B-Diffusers checkpoint) with
NVFP4QATConfig quantization. Uses ATTN_QAT_INFER attention backend.

Requirements:
    - GPU (default NVFP4 mode): RTX 5090-class Blackwell (sm_120a). The FP4
      linear path uses flashinfer's sm_120a cubins, which do not run on
      sm_100 (B200/B300), and the attn_qat_infer kernel hard-gates on sm_120.
    - GPU (--bf16 baseline): any supported GPU (the ATTN_QAT_INFER backend
      falls back to Flash Attention off sm_120).
    - TAEHV (optional): Follow install instructions at https://github.com/madebyollin/taehv

Usage:
    python nvfp4_qat_wan2_1_1_3b.py --taehv-checkpoint /path/to/taehv/taew2_1.pth           # NVFP4 QAD
    python nvfp4_qat_wan2_1_1_3b.py --taehv-checkpoint /path/to/taehv/taew2_1.pth --bf16    # BF16 baseline
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="NVFP4 QAD video generation benchmark")
    parser.add_argument("--bf16", action="store_true",
                        help="BF16 baseline (no NVFP4 quantization)")
    parser.add_argument("--taehv-checkpoint", default=None, metavar="PATH",
                        help="Path to taew2_1.pth; enables TAEHV tiny autoencoder decoding")
    parser.add_argument("--model", default="FastVideo/FastWan-QAD-1.3B",
                        help="Model path or HuggingFace ID")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile for the DiT")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--infer_steps", type=int, default=3)
    args = parser.parse_args()

    from benchmark_qad_wan2_1_1_3b import run_example
    run_example(args, "nvfp4_qat", "nvfp4_qad")


if __name__ == "__main__":
    main()
