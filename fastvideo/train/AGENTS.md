# Modular trainer

YAML `_target_` paths pick methods, models, and callbacks; there is no name
registry to update. Declare new knobs with explicit defaults in
`utils/training_config.py`.

- A model plugin wraps the inference DiT in `fastvideo/models/`; do not
  reimplement it.
- Teacher and critic models are roles under `models:` and arrive in
  `role_models`. A method never instantiates them.
- Method knobs go under `method`, sampler knobs under `method.sampling`.
  Scheduler and trajectory policy do not belong in model configs.
- Do not add imports from `fastvideo.training`.

## RL methods (`methods/rl/`)

- Decode latents with `ModelBase.decode_latents`, not VAE internals or inference
  pipelines.
- `manages_optimization()` returns True only for a nonstandard outer/inner loop,
  and callbacks, checkpointing, tracking, and validation must keep working.
- Rewards go in `methods/rl/rewards/`. Ported ones keep upstream attribution and
  SPDX headers.
- Test with fake models and fake scorers, without heavyweight checkpoints.
