# Pyramid-JiT validation

For inference commands and the current device scope, see the
[Pyramid-JiT inference guide](../../../docs/inference/pjit.md).

## Compare with Linum

Use these source and checkpoint revisions. The pipeline test verifies the Linum
checkout's revision and reads the supplied local weight directories or already
cached, pinned snapshots.

| Source | Revision |
| --- | --- |
| [Linum inference code](https://github.com/Linum-AI/pjit-21k/tree/95403933f3727abe947977c75915a53292e1d841) | `95403933f3727abe947977c75915a53292e1d841` |
| [Pyramid-JiT checkpoint](https://huggingface.co/Linum-AI/pjit-21k/tree/251725ad9a0618f0a4ba3cdf4a488d35312be352) | `251725ad9a0618f0a4ba3cdf4a488d35312be352` |
| [Qwen3.5-4B checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

Run from the FastVideo repository root with the reference dependencies available
in the same Python environment. Follow Linum's setup for the CUDA generator.

```bash
export PJIT_REFERENCE_ROOT=/path/to/pjit-21k-source
export PJIT_MODEL_DIR=/path/to/pjit-21k-weights
export PJIT_QWEN_MODEL_DIR=/path/to/qwen3.5-4b-weights

pytest -q -rs tests/local_tests/transformers/test_pjit_dit_parity.py
PJIT_ENCODER_DEVICE=mps PJIT_REAL_ENCODER_PARITY=1 \
  pytest -s -rs tests/local_tests/encoders/test_pjit_21k_qwen_parity.py
PJIT_RUN_MPS_PARITY=1 pytest -s -rs tests/local_tests/pjit/test_pipeline_parity.py -k mps
PJIT_RUN_CUDA_PARITY=1 pytest -s -rs tests/local_tests/pjit/test_pipeline_parity.py -k cuda
```

The pipeline comparisons run Linum and the public FastVideo Python example at
864 × 1216, seed 2, 50 Euler steps, and guidance scale 15 with Torch SDPA. The MPS
helper adapts the reference to share the CPU noise stream, execute FP64 operations
on CPU, and use BF16 autocast on Metal. The CUDA case invokes Linum's unchanged
`generate.py` with prompt rewriting disabled. Both tests report MS-SSIM, absolute
8-bit pixel errors, and the fraction of identical RGB pixels.

## Device-specific regression

The separate [PNG regression test](../../../fastvideo/tests/ssim/test_pjit_similarity.py)
compares FastVideo against a reviewed PNG for the selected GPU, Torch SDPA, and
quality tier. A reviewed target-GPU reference is pending. The normal test skips
before loading weights if the exact reference PNG is missing. Add
`--ssim-full-quality` to select the full-quality tier.

```bash
pytest -rs fastvideo/tests/ssim/test_pjit_similarity.py
```

If the reviewed reference is absent, bootstrap mode generates and uploads a
draft PNG using the configured Hugging Face token with dataset write access.
It then reports an expected failure pending review. Run on a mapped CUDA GPU.

```bash
pytest -rs fastvideo/tests/ssim/test_pjit_similarity.py --ssim-bootstrap-mode
```
