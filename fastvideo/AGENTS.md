# `fastvideo/` — Core Package

Inference + training framework for video DiTs. Public API entry:
`from fastvideo import VideoGenerator, PipelineConfig, SamplingParam`.

## Where to Look

| Task | Location |
|------|----------|
| Add a new pipeline class | `pipelines/basic/<model>/` + `configs/pipelines/<model>.py` + `register_configs(...)` in `registry.py` |
| Add a new model component | `models/<role>/<model>.py` + `configs/models/<role>/<model>.py` |
| Edit Wan's transformer, VAE, configs, or variants | `models/wan/` (see its `AGENTS.md`); the old paths are compatibility shims |
| Wire an existing model into a new pipeline | `pipelines/basic/<model>/presets.py` + reuse stages from `pipelines/stages/` |
| Add a converter | `scripts/checkpoint_conversion/` (separate `AGENTS.md`) |
| Add an attention backend | `.agents/skills/add-attention-backend/SKILL.md` |
| Add a runtime CLI flag | `fastvideo_args.py` (no ad-hoc `argparse` inside stages) |

## Conventions Specific Here

- `PipelineStage` subclasses (`pipelines/stages/`) own one verb each (encode,
  schedule, denoise, decode). Compose, don't fork.
- Every pipeline reads from a `PipelineConfig` subclass and a `SamplingParam`.
- Environment variables are declared in `envs.py` and read with
  `envs.NAME.get()`. Raw `os.environ` access to a FastVideo variable fails
  `tests/contract/test_env_policy.py` (`docs/contributing/env_vars.md`).
- Logger setup: `from fastvideo.logger import init_logger; logger =
  init_logger(__name__)`. Do not call `logging.getLogger` directly.
- Do not add imports between `train/` and `training/` (root `AGENTS.md`).

## Pre-Commit Exclusions (do not assume linted)

`.pre-commit-config.yaml` excludes `third_party/` (vendored; do not reformat),
`dataset/`, `tests/`, and `models/`. Hooks will not run there; follow the
style of sibling files and do not introduce new violations.

Exception: `models/wan/config.py`, `vae_config.py`, `pipeline_config.py`,
`definition.py`, and `__init__.py` are checked.
