# Repository Guidelines

## Setup and checks
- Editable install with lint and test extras:
  `UV_TORCH_BACKEND=cu126 uv pip install -e ".[dev]"` (`cu130` on CUDA 13).
- Enable hooks once:
  `pre-commit install --hook-type pre-commit --hook-type commit-msg`.
- Lint with `pre-commit run --files <changed paths>`. Do not call yapf, ruff,
  mypy, or codespell directly: pre-commit chains them with the project config
  and honors its excludes.
- The excludes in `.pre-commit-config.yaml` cover every `tests/` directory,
  `scripts/`, `examples/`, `.agents/`, `fastvideo-kernel/`, and most of
  `fastvideo/models/`. `(no files to check)` for those paths is deliberate;
  do not bypass it. Match neighboring style by hand there (120 columns).
- Tests: `pytest fastvideo/tests/ -v` (package), `pytest tests/ -v`
  (top level), `pytest fastvideo/tests/ssim/ -vs` (GPU SSIM regressions).
  Adding a test file does not always add it to CI; see
  `fastvideo/tests/AGENTS.md`.
- Kernel extensions: `cd fastvideo-kernel && ./build.sh`.
- New pipelines and attention backends need a regression test, plus SSIM
  coverage when output quality must be preserved.
- Docs pages are Markdown in `docs/`; `docs-site/` is the app that renders them.

## Two training stacks
- `fastvideo/training/` holds monolithic per-model pipelines. It is in
  maintenance mode and still owns the shipped recipes.
- `fastvideo/train/` is the modular trainer (methods × models × callbacks,
  YAML). New training work goes here.
- Pick the matching stack before editing. Do not migrate a pipeline between
  them without an explicit ask; their configs differ.
- Do not add imports across the two. `train/` still imports some helpers from
  `training/` (`rg 'fastvideo\.training' fastvideo/train`); that is existing
  debt, not a pattern to copy.

## Where instructions live
- Before editing a directory, read its nearest `AGENTS.md`. Not every tool
  loads nested ones for you. They are under `fastvideo/` (core, `attention`,
  `configs`, `layers`, `models`, `models/wan`, `pipelines`,
  `pipelines/basic/wan`, `pipelines/basic/magi_human`, `tests`,
  `tests/ssim`, `train`, `training`) and `scripts/checkpoint_conversion/`.
- `.agents/skills/` holds procedures for repeated tasks.
  `.agents/lessons/` holds past failures; search it for the area you touch.
- Put a reusable procedure in a skill or `docs/contributing/`, and a durable
  failure in `.agents/lessons/`. Do not keep codebase maps, experiment
  journals, or branch snapshots under `.agents/`.

## Commits and pull requests
- PR titles start with a bracketed tag such as `[feat]`, `[bugfix]`, `[perf]`,
  or `[docs]`; the merge bot blocks other titles. The accepted set is in
  `docs/contributing/pull_requests.md`. Keep one concern per PR.
- A PR states the problem and fix and includes the commands you ran with their
  output, or says which checks were not run and why. Attach sample outputs or
  screenshots for UI, demo, docs, and generation-quality changes.
