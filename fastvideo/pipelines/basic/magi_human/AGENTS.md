# daVinci-MagiHuman

Joint audio-video pipeline: the DiT denoises video and audio latents in one token
sequence. Variants: `base`, `distill`, `sr_540p`, `sr_1080p`, each T2V or TI2V.

**Not activated:** `fastvideo/registry.py` imports the presets but has no
`register_configs(...)` block, so `VideoGenerator.from_pretrained` does not
resolve these models, and there are no examples or SSIM test.

The audio VAE (`models/vaes/sa_audio.py`, `oobleck.py`) is shared with
`pipelines/basic/stable_audio/`.

## Parity invariants

Each was a long bug hunt. `JOURNAL.md` and the linked lessons have the causes.

1. **Video tokens are packed channel-major, `(C pT pH pW)`** (`_img2tokens` in
   `stages/latent_preparation.py`), as upstream `UnfoldNd` does. Channel-last
   packing passes parity against FastVideo's own packer and produces noise
   against the official one.
   `.agents/lessons/2026-05-07_silent-channel-major-packing-bugs.md`
2. **DiT dtypes:** the residual stream stays fp32, SDPA inputs are cast to bf16
   inside the attention call, its output is upcast to fp32 before the per-head
   gate, and there is no cast at block boundaries.
   `.agents/lessons/2026-05-07_dit-dtype-boundary-with-flash-attn.md`
3. **`--cast-bf16` conversion** (distill only) keeps the tensors in
   `_FP32_KEEP_SUFFIXES` in fp32. Cover renamed or added modules there; distill
   parity was silently wrong without it.
   `.agents/lessons/2026-05-07_conversion-cast-bf16-suffix-allowlist.md`
4. **One HF repo, `FastVideo/MagiHuman-Diffusers/<variant>`.**
   `maybe_download_model` downloads only the named subfolder (the whole repo is
   about 75 GB). `vae/`, `text_encoder/`, and `audio_vae/` are deliberately
   absent: `MagiHumanPipeline.load_modules` loads them from their upstream repos.

## What to re-run

Tests are in `tests/local_tests/magi_human/`; CI never runs them.

| Change | Re-run |
|---|---|
| Token packing (`stages/latent_preparation.py`) | `test_magi_human_pipeline_parity`, one SR test, and watch a decoded video |
| `stages/denoising.py`, `stages/sr_denoising.py` | All four pipeline parity tests (base, ti2v, sr540p, sr1080p) |
| `models/dits/magi_human.py` or its dtypes | `test_magi_human_parity` and `test_magi_human_distill_parity` first; for dtypes also trace layers (`fastvideo/hooks/activation_trace.py`) |
| The converter | Convert distill and run `test_magi_human_distill_parity` |
| `maybe_download_model` | Smoke-load every two-segment id in `registry.py` and one MagiHuman variant |
| `load_modules` | `test_magi_human_pipeline_smoke` and one full generation |
| `presets.py`, `pipeline_configs.py` | Both DiT parity tests |

To run them, accept the gated terms for `GAIR/daVinci-MagiHuman`,
`google/t5gemma-9b-9b-ul2`, and `stabilityai/stable-audio-open-1.0`, export
`HF_TOKEN`, and use a GPU. They also download Wan 2.2 TI2V-5B.

The Wan 2.2 VAE decode differs from Diffusers by about 8e-4 from fp32 operation
order. The test tolerance allows for it on purpose.
