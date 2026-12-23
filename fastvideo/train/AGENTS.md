# `fastvideo/train/` — Modular Training Framework

YAML-driven trainer composed from interchangeable **methods × models × callbacks**. Preferred location for new training code. (See sibling `fastvideo/training/AGENTS.md` for the legacy stack.)

## Composition Model

```
Trainer = Method × Model × [Callback...] × Config
```

- A **Method** owns the losses and optimizers (`single_train_step`,
  `get_optimizers`, `get_lr_schedulers`, `backward`).
- A **Model** owns the family-specific forward (`prepare_batch`, `add_noise`,
  `predict_noise`, `backward`; `CausalModelBase` adds streaming and caches).
- **Callbacks** subscribe to lifecycle hooks (`on_train_start`,
  `on_training_step_end`, `on_before_optimizer_step`, `on_validation_begin`,
  `on_validation_end`, `on_train_end`) and compose freely.
- **Config** is YAML. `utils/config.py:load_run_config` loads it and applies
  dotted-key CLI overrides (`--training.distributed.num_gpus 4`); the
  dataclasses are in `utils/training_config.py`. Classes are chosen by
  `_target_` paths, so there is no name registry to update.

## Adding a New Model Plugin

1. Subclass `ModelBase` (or `CausalModelBase`) in `models/<family>/`.
2. Wrap the existing inference DiT from `fastvideo/models/`. Do not
   reimplement.
3. Point `models.<role>._target_` at the class.

## Adding a New Method

1. Subclass `TrainingMethod` in `methods/<family>/`.
2. Implement `single_train_step(batch, iteration)` returning
   `(loss_map, outputs, metrics)`, plus `get_optimizers` and
   `get_lr_schedulers`.
3. Extra models (teacher, critic) are roles under `models:` and arrive in
   `role_models`. Never instantiate them inside the method.

## RL/RLHF Boundaries

- RL methods live under `methods/rl/`, subclass `TrainingMethod`, and own
  reward collection, advantage computation, policy loss, KL/reference terms,
  and optimizer cadence.
- Keep model-family forward logic and latent decoding in `ModelBase`
  wrappers. RL methods must use `ModelBase.decode_latents` rather than reach
  into VAE normalization internals or inference pipelines.
- Shared generation, grouped prompt sampling, validation helpers, and scheduler
  math belong under `methods/rl/common/`.
- Use `common/sampling.py` for generation and `common/prompt_sampling.py`
  for reusable patterns such as DiffusionNFT K-repeat.
- Return `manages_optimization() == True` only for a genuinely nonstandard
  outer/inner loop, implemented through
  `managed_train_step(data_stream, iteration)`. Existing callbacks,
  checkpointing, tracking, and validation must continue to work.

### Sampling and configuration

- Put method knobs under `method` and sampler knobs under
  `method.sampling`.
- A diffusers-style scheduler owns both its schedule and `step()` solver.
  Use `trajectory` only for higher-level ODE versus explicit re-noise
  behavior; missing timesteps means to ask the scheduler for its defaults.
- Avoid fixed timestep lists in examples unless reproducing a known baseline.
- Do not put scheduler or trajectory policy in model configs.

### Reward models

- Put reusable rewards under `methods/rl/rewards/` and export their builders
  from that package's `__init__.py`. Keep method-specific aggregation and
  advantage logic out of reward classes.
- Rewards receive decoded media and return one scalar per prompt/sample.
  Support `[B, C, H, W]` images and `[B, C, T, H, W]` videos when practical.
  Each reward must explicitly choose whether it evaluates the first frame,
  sampled frames, or the full video.
- Preserve upstream attribution and SPDX headers for ported reward code.

### RL tests

- Add fake-model tests for sampler/method behavior and fake-scorer injection
  for reward aggregation.
- Test config parsing, tensor layouts, weighted reward metrics, prompt grouping,
  and managed-optimization opt-in without loading heavyweight checkpoints.
- Confirm existing non-RL methods remain on the default Trainer path with
  `manages_optimization() == False`.

## Configs

Example YAML lives under `examples/train/`. Add new fields to
`utils/training_config.py` with explicit defaults; the dataclass is how knobs
are discovered.

## Anti-Patterns

- Adding imports from `fastvideo.training.*` (legacy stack). The existing
  helper imports are debt (root `AGENTS.md`).
- Adding a new training method as a fork of an existing pipeline file. Compose
  via `Method` instead.
- Logging via stdlib `logging` — use `init_logger(__name__)`.
- Mutating the global state of a model in a callback. Callbacks operate on the
  trainer state object passed in.
- Binding RL methods to inference pipeline classes.
- Hardcoding scheduler timesteps or embedding reward-model code inside one RL
  method.
