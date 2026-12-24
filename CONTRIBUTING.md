# Contributing to FastVideo

FastVideo makes open video models fast to run and train. We would rather merge
one change we fully understand than ten we do not.

## What helps most

- Bug fixes with a test that fails without the fix.
- Speed or memory improvements with before and after numbers.
- Reproducing an issue on hardware we do not have.
- Reviewing someone else's PR.
- Docs that fix something you got stuck on.

The [roadmap](docs/roadmap.md) lists what we are working on. Issues labeled
`help wanted` are agreed and open to anyone.

## Agree on it first

Small bug fixes and docs fixes can go straight to a PR. Open an issue and wait
for a maintainer's yes before you write:

- a new model (see the [model policy](docs/contributing/model_policy.md))
- a new feature, dependency, config option or public API
- a refactor, or a cleanup across many files

We may close a PR that skips this step, even if the code is good.

## Using coding agents

Use any tool you like. Most of us work with agents every day. The standard is the
same however the code was written:

- **You own it.** Read the whole diff before you open the PR. Be ready to explain
  any line in your own words.
- **You ran it.** Report only tests and numbers you saw. Say what you did not test.
- **You are there.** Answer review comments yourself. We do not accept PRs that an
  agent opens or replies to with nobody watching.
- **Say so.** One line in the PR on how you used an agent is enough.

We close PRs that miss this without a detailed review.

## Code we like to merge

- One change per PR, as small as it can be.
- It looks like the code around it and reuses what is there.
- Comments explain why, not what. Delete any that repeat the code.
- No handling for errors that cannot happen, and no options nobody asked for.
- Tests check behavior that could really break.
- Replaced code is deleted in the same PR.

[REVIEW.md](REVIEW.md) lists what reviewers check.

## Set up

You need Linux or WSL, Python 3.10 to 3.12, and an NVIDIA GPU for most inference
and training work. Apple Silicon works for the MLX runtime.

```bash
git clone https://github.com/hao-ai-lab/FastVideo.git && cd FastVideo
uv venv --python 3.12 --seed && source .venv/bin/activate

# cu130 on CUDA 13
UV_TORCH_BACKEND=cu126 uv pip install -e ".[dev]"
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Before you push, run `pre-commit run --all-files` and the tests for the code you
changed. The [testing guide](docs/contributing/testing.md) helps you pick them.
[Pull requests](docs/contributing/pull_requests.md) covers titles, CI and merging.

## After you open a PR

- Keep it current. If we ask for changes and hear nothing for 30 days, we may
  close it. You can reopen it when you are ready.
- Please finish your open PRs before starting more.
- [MAINTAINERS.md](MAINTAINERS.md) explains who reviews and how to become a
  reviewer.

## Questions

Ask in [GitHub Discussions](https://github.com/hao-ai-lab/FastVideo/discussions)
or on Slack, linked from the [README](README.md). Report security problems
through [SECURITY.md](SECURITY.md), not a public issue. Our
[code of conduct](CODE_OF_CONDUCT.md) applies everywhere.
