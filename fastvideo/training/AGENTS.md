# `fastvideo/training/` — Legacy Monolithic Training Pipelines

> **Status:** maintenance mode. New training work should go in `fastvideo/train/`.
> Existing shipped recipes (Wan, LTX-2, Matrix-Game 2.0, Cosmos 2.5) still live here.

## Style of This Stack

- One file per (model × method). Subclass an existing pipeline if your config is
  a near-clone; otherwise fork and rename.
- Launch with `torchrun` through `runner.py` (`--pipeline-class`,
  `--pipeline-module`); running a pipeline file directly is deprecated.
  Distributed setup goes through `fastvideo.distributed`.
- Configs are flat CLI flags from `TrainingArgs.add_cli_args` in
  `fastvideo/fastvideo_args.py`. No YAML.

## Wan I2V Conditioning

The I2V conditioning tensor is `[mask(temporal_compression_ratio channels),
image_latents(16)]` concatenated with the 16-channel noise on the channel dim.
The mask is one on the first latent frame across all temporal-compression
channels and zero elsewhere. Read `temporal_compression_ratio` from
`training_args.pipeline_config.vae_config.arch_config` (inference:
`self.vae.temporal_compression_ratio`); never hardcode 4
(`wan_i2v_training_pipeline.py:_prepare_dit_inputs` still does; do not copy
it). The construction is duplicated in `wan_i2v_training_pipeline.py`, `wan_i2v_distillation_pipeline.py`,
`matrixgame2_self_forcing_distillation_pipeline.py`, and
`pipelines/stages/image_encoding.py` — keep them consistent.

`WanTransformer3DModel` shards the flattened token sequence after patch
embedding, so these pipelines pass full-length conditioning and never pre-shard
it; see `fastvideo/models/wan/AGENTS.md`.

## When to Touch a File Here

- Bugfix or behavior tweak to a shipped recipe (Wan, LTX-2, Matrix-Game 2.0).
- Performance / memory regression in `training_utils.py`.
- New attention backend that needs distillation-time wiring.

## When to NOT Touch a File Here

- Adding a new model's training. Build it in `fastvideo/train/` instead.
- Adding a new training method (DMD2 variant, new self-forcing variant) for a
  model that already has a `train/` plugin. Add a method class in
  `train/methods/`.
- Refactoring shared utilities. The new stack owns the modular utilities now.

## Cross-Stack Rule

Never import `fastvideo.train` from here, and do not add new imports from
`fastvideo/train/` into this stack; mixing them creates cyclic dependency
hazards. `train/` already imports some helpers from `training_utils`,
`trackers`, and `checkpointing_utils`, so changing those affects both
stacks.
