# Legacy training pipelines

Maintenance mode: fix shipped recipes here; build new models and methods in
`fastvideo/train/`.

- Launch with `torchrun` through `runner.py` (`--pipeline-class`,
  `--pipeline-module`). Running a pipeline file directly is deprecated.
- **Wan I2V conditioning** is `[mask(temporal_compression_ratio channels),
  image_latents(16)]`, concatenated with the noise on the channel dim; the mask
  is one on the first latent frame only. Read `temporal_compression_ratio` from
  the VAE config, never hardcode 4
  (`wan_i2v_training_pipeline.py:_prepare_dit_inputs` still does). The
  construction is duplicated in `wan_i2v_training_pipeline.py`,
  `wan_i2v_distillation_pipeline.py`,
  `matrixgame2_self_forcing_distillation_pipeline.py`, and
  `pipelines/stages/image_encoding.py`; keep them consistent.
- Pass full-length conditioning; the Wan transformer does the sharding
  (`fastvideo/models/wan/AGENTS.md`).
- Never import `fastvideo.train` here. `train/` imports `training_utils`,
  `trackers`, and `checkpointing_utils`, so changing them affects both stacks.
