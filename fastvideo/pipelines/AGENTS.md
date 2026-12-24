# Pipelines

Pipelines compose `PipelineStage`s (`stages/base.py`); each model's pipeline
lives in `basic/<model>/`.

- Three registrations are easy to miss: a module-level `EntryClass` in the
  pipeline module (for `pipeline_registry.py`), a `register_configs(...)` block
  in `fastvideo/registry.py`, and an import of the preset constants in its
  `_register_presets`.
- Sampling defaults go in `presets.py` and per-request knobs in
  `SamplingParam`, not in `PipelineConfig`.
- Keep Wan expert selection, first-frame VAE execution, and DMD or causal
  recipes out of the shared `stages/denoising.py`; they live in
  `basic/wan/stages/`. Legacy sampler imports stay lazy to avoid import cycles.
