# MAGI-2 Preview parity tests

Checks of the FastVideo MAGI-2 Preview port against the official code,
SandAI-org/MAGI-2-preview at `073c84f2102ec3c9287623113a103c14402770ad`, and
the release weights `sand-ai/MAGI-2-preview` at `2dea51b64db47ee5b4402d36fd90829a0c58913b`.

## Setup

```bash
git clone https://github.com/SandAI-org/MAGI-2-preview magi2-official
git -C magi2-official checkout 073c84f2102ec3c9287623113a103c14402770ad
hf download sand-ai/MAGI-2-preview --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
    --include "preview/*" "vae/*" "stable-audio-open-1.0/*" "text_encoder/*.json" --local-dir MAGI-2-preview
python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py --src MAGI-2-preview --dst MAGI-2-preview-FastVideo
```

| Variable | Default | Used by |
|---|---|---|
| `MAGI2_OFFICIAL_REF_DIR` | `<repo>/../magi2-official` | every test |
| `MAGI2_RELEASE_DIR` | `<repo>/../magi2-weights/MAGI-2-preview` | real-weight tests |
| `MAGI2_FASTVIDEO_DIR` | `<repo>/../magi2-weights/MAGI-2-preview-FastVideo` | real-weight and text-encoder tests |

`tests/local_tests/helpers/magi2_official.py` imports the official modules.
Their FlashAttention-3, MagiAttention and MagiCompiler imports are Hopper-only, so they are replaced by stubs for
the duration of the import (the FA3 stub computes attention as an explicit fp32 softmax, or with the port's SDPA
kernel for full-size inputs).

## Tests

| File | GPUs | What it shows |
|---|---|---|
| `test_magi2_components.py` | 1 | Sink attention equals softmax over `[scores, sink]`; both MoE backends match a per-token fp32 reference; routing equals the official functions |
| `test_magi2_preview_tiny_parity.py` | 1 | Same state-dict layout as the official model; a reduced DiT forward is bit-identical to the official one |
| `test_magi2_real_weights_parity.py` | 1 | Converted Stable Audio decoder decodes exactly like the official one; real layers 0 (dense) and 2 (MoE) are bit-identical |
| `test_magi2_packing_parity.py` | 0 | Token packing/unpacking and prompt normalization equal the official data proxy |
| `test_magi2_text_encoder_parity.py` | 1 (~55 GB) | Qwen3.5-27B prompt embeddings equal the official encoder's, for English, CJK and JSON prompts |
| `test_magi2_sp_parity.py` | 2 | Sequence + expert parallel forward matches the single-GPU one (bf16 tolerance; routing pinned, with a wrong-expert negative control) |
| `test_magi2_i2v_parity.py` | 0-1 (~6 GB) | Image-to-video: the `<Figure 1>` prompt hint and special-token pooling, image preprocessing and the Wan2.2 VAE image latent equal the official code; the packed CFG step with the image block equals the official data proxy (with and without `use_ref_for_uncond`); a reduced DiT forward with the image block is bit-identical |
| `test_magi2_i2v_pipeline_smoke.py` | 1-2 (~13 GB) | `VideoGenerator` with `image_path` on the tiny repo: the image changes the output and does not leak into a later text-to-video request |
| `test_magi2_pipeline_smoke.py` | 1-2 (~13 GB) | `VideoGenerator` end to end on a converted-layout repo with a random-weight DiT and text encoder (`_tiny_repo.py`) and the real VAE/audio VAE: 125 frames at 512x896, muxed at 12.5 fps with 10 s of 44.1 kHz stereo audio |

The bitwise tests remove every source of rounding difference: the same attention kernel on both sides,
`torch.compile` disabled (the official model compiles its SwiGLU7 and RMSNorm), the official RMSNorm on its torch
path, deterministic torch algorithms and the MoE kernel's sequential scatter (the official `--deterministic`).
With random weights, top-k routing turns bf16-level noise into large output differences, so the full-model checks
are bitwise rather than tolerance-based.

```bash
pytest tests/local_tests/magi2/ -v -s
```

## Notes

- The official Triton MoE kernel's Hopper tiles exceed B200 tensor memory at `d_head=256`; the vendored copy uses
  smaller tiles on Blackwell, and the real-weight test gives the official kernel the same tiles.
- On B200 the PyTorch grouped-GEMM expert path is about 3.5x faster than the Triton kernel, so `auto` picks it there.
