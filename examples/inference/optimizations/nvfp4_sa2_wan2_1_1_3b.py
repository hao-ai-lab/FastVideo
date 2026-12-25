"""NVFP4 QAD inference example with SageAttention 2 backend.

Runs FastWan-QAD-1.3B-SA2 (a distilled Wan2.1-T2V-1.3B-Diffusers checkpoint) with
NVFP4QATConfig quantization. Uses the SAGE_ATTN attention backend.

Requirements:
    - GPU (default NVFP4 mode): RTX 5090-class Blackwell (sm_120a). The NVFP4
      linear path uses flashinfer's cutlass FP4 gemm, which has no fallback.
    - GPU (--bf16 baseline): sm89+ (H100, L40S, RTX 4090, Ada Lovelace, or newer)
    - sageattention: pip install sageattention
    - TAEHV (optional): Follow install instructions at https://github.com/madebyollin/taehv

Usage:
    python nvfp4_sa2_wan2_1_1_3b.py --taehv-checkpoint /path/to/taehv/taew2_1.pth           # NVFP4 + SageAttn2
    python nvfp4_sa2_wan2_1_1_3b.py --taehv-checkpoint /path/to/taehv/taew2_1.pth --bf16    # BF16 baseline
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="NVFP4 QAD + SageAttention2 video generation benchmark")
    parser.add_argument("--bf16", action="store_true",
                        help="BF16 baseline (no NVFP4 quantization)")
    parser.add_argument("--taehv-checkpoint", default=None, metavar="PATH",
                        help="Path to taew2_1.pth; enables TAEHV tiny autoencoder decoding")
    parser.add_argument("--model", default="FastVideo/FastWan-QAD-1.3B-SA2",
                        help="Model path or HuggingFace ID")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile for the DiT")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--infer_steps", type=int, default=3)
    args = parser.parse_args()

    from benchmark_qad_wan2_1_1_3b import run_example
    run_example(args, "nvfp4_sa2", "nvfp4_sa2")


if __name__ == "__main__":
    main()
