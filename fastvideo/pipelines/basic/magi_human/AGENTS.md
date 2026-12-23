# `fastvideo/pipelines/basic/magi_human/` — daVinci-MagiHuman

Single-stream joint audio-video pipeline: the DiT denoises video and audio
latents in one token sequence with no cross-attention. Variants: `base`,
`distill`, `sr_540p`, `sr_1080p`, each T2V or TI2V.

**Not activated on `main`:** `fastvideo/registry.py` imports the presets but has
no `register_configs(...)` block, and there are no examples or SSIM test. Do not
assume `VideoGenerator.from_pretrained` resolves these models.

Read the parity invariants and cross-refs before editing this pipeline.
`JOURNAL.md` has the root-cause writeups.

Files outside this directory that belong to the port:

- `fastvideo/models/dits/magi_human.py`,
  `fastvideo/configs/models/dits/magi_human.py`
- `fastvideo/models/encoders/t5gemma.py`,
  `fastvideo/configs/models/encoders/t5gemma.py`
- `fastvideo/models/vaes/sa_audio.py` and `oobleck.py` (shared with
  `pipelines/basic/stable_audio/`)
- `scripts/checkpoint_conversion/convert_magi_human_to_diffusers.py`,
  `push_magi_human_to_hf.py`
- `tests/local_tests/magi_human/` (GPU parity, not run in CI),
  `tests/local_tests/helpers/magi_human_upstream.py`

## Parity Invariants

These are **load-bearing**. Each one was a multi-wave bug hunt in the original
port. Breaking any of them re-introduces a known production-only regression.
See the matching lesson under `.agents/lessons/`.

### 1. Channel-major video token packing

Video tokens must be packed **`(C pT pH pW)`** — channel-major.

```python
# CORRECT
einops.rearrange(x, "b c (T pT) (H pH) (W pW) -> b (T H W) (C pT pH pW)", ...)
# WRONG — produced pure noise in production E2E despite passing pipeline parity
einops.rearrange(x, "b c (T pT) (H pH) (W pW) -> b (T H W) (pT pH pW C)", ...)
```

Upstream `UnfoldNd` packs channel-major. Mismatching this passes the FastVideo
self-parity test (both sides use FastVideo's packer) but breaks against the
official reference, which only surfaces in production E2E. Lives in
`stages/latent_preparation.py` — search for `_img2tokens`.

→ `.agents/lessons/2026-05-07_silent-channel-major-packing-bugs.md`

### 2. DiT dtype boundary discipline

Across DiT block boundaries, the residual stream **stays fp32**. SDPA inputs
are cast to bf16 inside the attention call. Post-attention output is upcast to
fp32 before the per-head gating multiply. **There is no block-boundary cast.**

These four rules are cumulative — relaxing any one re-introduces measurable
parity drift (worst case `diff_max=0.5`, best case `diff_max≈1e-3` which is
still not bit-exact).

→ `.agents/lessons/2026-05-07_dit-dtype-boundary-with-flash-attn.md`

### 3. Conversion `_FP32_KEEP_SUFFIXES` allowlist

`scripts/checkpoint_conversion/convert_magi_human_to_diffusers.py --cast-bf16`
(off by default; meant for the distill subfolder) casts fp32 DiT weights to
bf16. `_FP32_KEEP_SUFFIXES` keeps norms, RoPE bands, adapter embedders, and the
final heads in fp32, matching the base checkpoint. The distill
DiT was the canary: its parity went from `diff_mean=0.114` (silently wrong)
to bit-exact when the allowlist was fixed.

If you add or rename DiT modules, check that any fp32-required tensors are
covered by `_FP32_KEEP_SUFFIXES` and re-run `test_magi_human_distill_parity`.

→ `.agents/lessons/2026-05-07_conversion-cast-bf16-suffix-allowlist.md`

### 4. Umbrella HF repo layout

Variants are subfolders of one repo,
`FastVideo/MagiHuman-Diffusers/<variant>`.
`fastvideo/utils.py:maybe_download_model` treats a three-segment
`org/repo/subfolder` id as "download only that subtree" (not the full ~75 GB).
The `vae/`, `text_encoder/`, and `audio_vae/` folders are **deliberately
absent**: `MagiHumanPipeline.load_modules` lazy-loads the shared components from
their upstream repos (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `google/t5gemma-9b-9b-ul2`,
`stabilityai/stable-audio-open-1.0`). This relies on
`verify_model_config_and_directory` honoring `model_index.json`.

## Cross-Refs (If you change X, re-run Y)

| If you touch... | Re-run at minimum |
|---|---|
| `stages/latent_preparation.py` (any token packing) | `test_magi_human_pipeline_parity` (base T2V) **and** one of the SR-540p/1080p tests **and** a decoded end-to-end video, viewed |
| `stages/denoising.py` or `stages/sr_denoising.py` | All four pipeline-parity tests (`{base, ti2v, sr540p, sr1080p}_pipeline_parity`) |
| `fastvideo/models/dits/magi_human.py` (any layer) | `test_magi_human_parity` and `test_magi_human_distill_parity` (DiT-level) **before** the pipeline tests |
| Anything dtype-related in the DiT | All DiT parity tests + verify the residual-stream dtype invariant manually with a layer-by-layer hook trace (see `fastvideo/hooks/activation_trace.py`) |
| `scripts/checkpoint_conversion/convert_magi_human_to_diffusers.py` | Convert the distill checkpoint and run `test_magi_human_distill_parity` (it's the canary for `_FP32_KEEP_SUFFIXES`) |
| `fastvideo/utils.py:maybe_download_model` (3-segment detector) | Smoke-load every existing 2-segment HF id in `registry.py` plus one MagiHuman variant |
| `magi_human_pipeline.py:load_modules` | `test_magi_human_pipeline_smoke` + one full end-to-end generation |
| `presets.py` or `pipeline_configs.py` | Both DiT parity tests (preset wiring leaks into module construction) |

## Run Book

Accept the gated terms for `GAIR/daVinci-MagiHuman`,
`google/t5gemma-9b-9b-ul2`, and `stabilityai/stable-audio-open-1.0` on Hugging
Face and export `HF_TOKEN`. The tests also download Wan 2.2 TI2V-5B weights.
Then, on a GPU:

```bash
pytest tests/local_tests/magi_human/ -v -s
```

## Open Questions

- **OQ-7** — Wan VAE decode shows a max diff of ~8e-4 against the diffusers
  reference (not bit-exact). Root cause is a known fp32 op-order drift in the
  Wan 2.2 VAE itself, not MagiHuman wiring. Tracked in `JOURNAL.md`. Documented
  here so the test author knows the tolerance is intentional, not a regression.
