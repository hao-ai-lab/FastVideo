# Repository Guidelines

## Setup and checks
- Install with `UV_TORCH_BACKEND=cu126 uv pip install -e ".[dev]"` (`cu130` on
  CUDA 13), then
  `pre-commit install --hook-type pre-commit --hook-type commit-msg`.
- Lint with `pre-commit run --files <changed paths>`, not by calling yapf, ruff,
  mypy, or codespell.
- Hooks skip `tests/`, `scripts/`, `examples/`, `.agents/`, `fastvideo-kernel/`,
  `fastvideo/dataset/`, and most of `fastvideo/models/`. `(no files to check)`
  there is deliberate: match neighboring style by hand (120 columns). Do not
  reformat `third_party/`.
- A new test file is not necessarily run by CI; see `fastvideo/tests/AGENTS.md`.
- New pipelines and attention backends need a regression test, plus SSIM
  coverage when output quality must be preserved.
- Docs pages live in `docs/`; `docs-site/` only renders them.

## Two training stacks
- New training work goes in `fastvideo/train/`. `fastvideo/training/` is in
  maintenance mode and still owns the shipped recipes.
- Do not move a recipe between them unless asked, and do not add imports across
  them. The imports `train/` already has from `training/` are debt, not a
  pattern.

## Where instructions live
- Read the nearest `AGENTS.md` before editing a directory. Not every tool loads
  nested ones for you.
- Search `.agents/lessons/` for the area you touch, and add a lesson for a
  durable failure. Put reusable procedures in a skill or `docs/contributing/`.
  No codebase maps, journals, or branch snapshots under `.agents/`.

## Before you open a pull request
- Search open pull requests and issues for the same work. If it exists, stop and
  tell the person.
- Do not open one until the person has read the full diff.
- One concern per PR: no unrelated cleanup, no comments that restate the code.
- Report only tests that were run, with their output, and say what was skipped
  and why. Attach sample outputs for UI, docs, and generation-quality changes.
- Start the title with a bracketed tag such as `[feat]`, `[bugfix]`, `[perf]`,
  or `[docs]`; the merge bot blocks other titles
  (`docs/contributing/pull_requests.md` lists them).
- See [CONTRIBUTING.md](CONTRIBUTING.md).
