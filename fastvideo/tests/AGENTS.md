# `fastvideo/tests/` — Package-Level Test Suite

> **Pre-commit excludes `fastvideo/tests/`.** Lint/format hooks do not run on
> files here. Match style of neighboring tests manually.

## Run Commands

```bash
pytest fastvideo/tests/ -v                        # All package tests
pytest fastvideo/tests/encoders/ -v               # One domain
pytest fastvideo/tests/ssim/ -vs                  # SSIM (GPU-heavy; see ssim/AGENTS.md)
pytest fastvideo/tests/ssim/ -vs --ssim-full-quality   # Full-quality SSIM params
pytest tests/ -v                                  # Top-level repo tests (different scope)
python fastvideo/tests/ssim/ci_runner.py          # Four-GPU Slurm-style SSIM scheduler
```

`tests/local_tests/` (top level) holds parity and behavior checks that need
local weights or reference clones. CI never runs them.

## Conventions

- Name files `test_<feature>_<expected_behavior>.py`. Place near the domain
  (`tests/encoders/test_t5_*.py`, not `tests/test_everything.py`).
- Use the `distributed_setup` fixture for any test that touches
  `fastvideo.distributed.*`. It seeds torch + numpy and tears down the PG.
- GPU tests must `pytest.skip(...)` when hardware is missing — never `xfail`.
  Document `REQUIRED_GPUS` near the top for SSIM tests (see ssim/AGENTS.md).
- Guard `nightly/` and `performance/` tests (for example skip unless
  `FASTVIDEO_TEST_NIGHTLY=1`) so the default `pytest fastvideo/tests/` stays
  fast.

## CI Wiring

A new test file is not automatically run by CI. Check where your directory
goes:

- `.buildkite/scripts/unit_test.sh` runs some directories whole (for example
  `api/`, `contract/`, `loader/`, `pipelines/`, `stages/`, `attention/`, and
  `train/` except `train/models/` and `train/methods/`), with `-m "not gpu"`. For `distributed/`, `training/`, `inference/`, `layers/`,
  and `modal/` it names individual files: add yours.
- GPU lanes are in `.buildkite/scripts/lanes/*.sh`; some name their files.
- `mlx/` tests are listed one by one in
  `.github/workflows/ci-macos-mlx.yml`, in both MLX jobs.
- `contract/test_ci_test_collection.py` fails when a test **directory** is
  neither collected nor allowlisted. It does not notice a new file in a
  directory that is listed file by file.

See the [testing guide](../../docs/contributing/testing.md).

CPU-only tests still import GPU backends transitively
(`attention/backends/vmoba.py` and `sla.py` import `fastvideo_kernel`), which
fails on a GPU-less host with `RuntimeError: 0 active drivers`. Stub
`fastvideo_kernel` (`moba_attn_varlen`, `process_moba_input`,
`process_moba_output`, and `triton_kernels.sla_triton._attention`) or run
inside the CI container.

## Slurm CI

`ssim/ci_runner.py` discovers `test_*.py` files under `ssim/` and runs one
subprocess per `*_MODEL_TO_PARAMS` key on four GPUs. New SSIM tests need no
pipeline wiring; declare `REQUIRED_GPUS = N`.

The helpers in `tests/modal/` are dormant manual rollback code. Do not add a
Buildkite or slash-command route to them.

## Anti-Patterns

- Adding a hard-coded path to a model checkpoint without a corresponding
  `pytest.skip` when the path is missing.
- Forgetting `cleanup_dist_env_and_memory()` in tests that bypass the
  `distributed_setup` fixture — tears the next test in the worker.
- Putting Slurm host policy or credentials in repository-owned lane scripts.
