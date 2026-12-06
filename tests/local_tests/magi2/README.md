# MAGI-2 Preview parity tests

Checks of the FastVideo MAGI-2 Preview port against the official code,
SandAI-org/MAGI-2-preview at `073c84f2102ec3c9287623113a103c14402770ad`, and
the release weights `sand-ai/MAGI-2-preview` at `2dea51b64db47ee5b4402d36fd90829a0c58913b`.

## Setup

```bash
git clone https://github.com/SandAI-org/MAGI-2-preview magi2-official
git -C magi2-official checkout 073c84f2102ec3c9287623113a103c14402770ad
hf download sand-ai/MAGI-2-preview --revision 2dea51b64db47ee5b4402d36fd90829a0c58913b \
    --include "preview/*" "refiner/*" "turbo_vae/*" "stable-audio-open-1.0/*" "text_encoder/*.json" \
    --local-dir MAGI-2-preview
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
kernel for full-size inputs). The refiner also imports FlashAttention 2, which is not installed: its rotary embedding
is replaced by the refiner's own torch implementation, and its `flash_attn_func` by an fp32 softmax that returns the
log-sum-exp. For bitwise runs the official window attention (`flex_flash_attn_func`, MagiAttention on Hopper) is
replaced by PyTorch FlexAttention on the boolean mask spelled out from the official `(q_range, k_range)` pairs, so
both sides share the kernel but not the mask construction.

## Tests

| File | GPUs | What it shows |
|---|---|---|
| `test_magi2_components.py` | 1 | Sink attention equals softmax over `[scores, sink]`; both MoE backends match a per-token fp32 reference; routing equals the official functions |
| `test_magi2_preview_tiny_parity.py` | 1 | Same state-dict layout as the official model; a reduced DiT forward is bit-identical to the official one |
| `test_magi2_real_weights_parity.py` | 1 | Converted Stable Audio decoder decodes exactly like the official one; real layers 0 (dense) and 2 (MoE) are bit-identical |
| `test_magi2_packing_parity.py` | 0 | Token packing/unpacking and prompt normalization equal the official data proxy |
| `test_magi2_text_encoder_parity.py` | 1 (~55 GB) | Qwen3.5-27B prompt embeddings equal the official encoder's, for English, CJK and JSON prompts |
| `test_magi2_sp_parity.py` | 2 | Sequence + expert parallel forward matches the single-GPU one (bf16 tolerance; routing pinned, with a wrong-expert negative control) |
| `test_magi2_pipeline_smoke.py` | 1-2 (~13 GB; ~45 GB for 1080p) | `VideoGenerator` end to end on a converted-layout repo with a random-weight DiT and text encoder (`_tiny_repo.py`) and the real VAE/audio VAE: 125 frames at 512x896, muxed at 12.5 fps with 10 s of 44.1 kHz stereo audio. With a random-weight refiner and the real Turbo VAE (`refine_enabled=True`): 249 frames at 1088x1920 muxed at 25 fps |
| `test_magi2_refiner_parity.py` | 1 | Refiner token packing/unpacking, the window-attention mask (dense on small layouts, sampled rows of the 1080p layout), the ZeroSNR sigmas and the re-noised initial latent equal the official ones exactly; a reduced refiner is bit-identical to the official one; against the release's own non-Hopper window attention (FA2 per range plus LSE merge) the port differs as much as the official model does with FlexAttention |
| `test_magi2_refiner_real_weights_parity.py` | 1 | Real refiner pre-adapter, layers 0-2 and post-adapter are bit-identical to the official ones |
| `test_magi2_turbo_vae_parity.py` | 1 | The converted Turbo VAE equals the release's EMA weights and decodes bit for bit like the official `TurboVAED`, for single-chunk, padded and multi-chunk clips |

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
- Refiner gaps the local tests cannot close: the release applies RoPE with flash-attn's Triton kernel (here the same
  formula in torch, both in fp32), runs window attention with MagiAttention on Hopper (here FlexAttention on both
  sides, plus the tolerance check against the FA2 fallback), and `magi_compile`s the Turbo VAE decode (here eager on
  both sides).
