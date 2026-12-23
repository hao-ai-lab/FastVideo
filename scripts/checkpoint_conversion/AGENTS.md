# `scripts/checkpoint_conversion/` — Official → FastVideo Converters

> **Pre-commit excludes `scripts/`.** Format / lint by hand against neighboring
> converters before opening a PR.

Name a converter `convert_<model>_*.py` or `<model>_to_<format>.py`.

## Authoring a New Converter

1. **Prototype the FastVideo-native component first** under
   `fastvideo/models/<role>/<model>.py`. Its `state_dict()` is the target
   surface — never the other way around.
2. Mirror the official-checkpoint key pattern → FastVideo-native key pattern in
   a `param_names_mapping` (declared on the arch config in
   `fastvideo/configs/models/<role>/<model>.py`).
3. The converter's only job: load the official checkpoint, apply the mapping
   (with split/fuse for QKV / packed MLP), and write a safetensors directory
   that the `ComponentLoader` (`fastvideo/models/loader/`) can read.
4. Record intentionally skipped keys (training-only EMA, optimizer state,
   logvar, dynamic buffers) in a constant near the top of the converter — with
   a one-line reason each.
5. If the converter casts precision, keep an explicit fp32 allowlist and run
   parity for every variant
   (`.agents/lessons/2026-05-07_conversion-cast-bf16-suffix-allowlist.md`).
6. Add a smoke test under `tests/local_tests/<model>/` or
   `fastvideo/tests/<role>/` that loads the converted weights and runs a
   parity assertion against the official reference (1 forward pass).
   `tests/local_tests/` never runs in CI and a weight-dependent test elsewhere
   runs only if a lane names it, so run it yourself and report the result.

## Cross-Reference

- `fastvideo/layers/AGENTS.md` — which native layer to target (fused QKV,
  parallel MLP, etc.). Determines the split/fuse logic in the converter.
- `fastvideo/models/AGENTS.md` — model-side discipline (lint excluded, native
  state-dict is the source of truth).

## Anti-Patterns

- Hard-coding tensor renames inside the model class instead of the converter.
- Converting via a private fork of `transformers` / `diffusers` weight loaders.
  Read tensors directly with `safetensors` or `torch.load`.
- Pushing to HF before the validate / smoke test passes locally.
- Skipping the explicit "skipped keys" list — it documents intent and prevents
  silent precision loss across re-conversions.
