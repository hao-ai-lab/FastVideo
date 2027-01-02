# Wan model family

This package owns the Wan transformers, VAE, configs, and variant definitions.
The Wan files left under `models/dits/`, `models/vaes/`, `configs/models/`, and
`configs/pipelines/` are compatibility aliases.

## Invariants

- Keep old paths as explicit aliases, not subclasses or copies, including
  `t5_postprocess_text` for old serialized configs and the VAE's cache context
  variables and compile predicate.
- Keep `__init__.py` lightweight: no eager model or pipeline imports.
- Keep `definition.py` data-only: it names configs and presets and does not copy
  their defaults. Declaration order is first-match detector order. Checkpoint
  manifests and explicit pipeline overrides still choose the pipeline.
- Registry architecture names, state-dict keys, layer names, and mappings are
  compatibility contracts. Each `EntryClass` stays in exactly one module.
- `vace_transformer.py`: VACE arch and checkpoint mappings live in
  `vace_config.py`; do not copy them into `transformer.py` or add a `models/dits/`
  shim. VACE is dense-only and rejects a sparse backend request before it builds
  weight-bearing layers.
- `causal_transformer.py`: preserve the cache layout, sink eviction,
  absolute/relativistic RoPE, and the global-attention window limit.
- `vae.py`: preserve latent normalization, first-frame handling, cache reset,
  streaming, tiling, and compile conditions. Do not merge the Cosmos25, Gen3C,
  or LingBotWorld2 VAE adapters into it.
- `WanTransformer3DModel.forward` shards the flattened token sequence after
  patch embedding. Callers pass full-length latents and conditioning; a pipeline
  that pre-shards along time, even only the image conditioning, no longer matches
  the noise and shards the rest twice.

## Checks

Run `bash scripts/validate_wan.sh <vae|dense|causal|all> [golden|parity|default]`
from the repo root on a GPU; it stops at the first failed boundary. Without one:

```bash
pytest fastvideo/tests/api/test_wan_definitions.py -q
pytest fastvideo/tests/api/test_wan_vace_definitions.py -q
pytest fastvideo/tests/loader/test_wan_family_imports.py -q
pytest fastvideo/tests/contract/test_merge_ci_plan.py -q
pytest fastvideo/tests/vaes/test_wan_vae_compile.py -q
```

A relocation needs numerical evidence against the unchanged parent; aliases alone
are not proof.
