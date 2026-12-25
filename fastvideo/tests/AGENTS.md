# Package tests

- Hooks skip this directory; match neighboring tests by hand.
- `tests/local_tests/` (top level) holds parity checks that need weights or
  reference clones. CI never runs them and they skip when an input is missing, so
  read the passed and skipped counts.
- Compare parity with the official implementation, not with FastVideo's own
  helpers: two sides sharing one packer passed while the model produced noise.
- Do not overwrite a golden or reference file with new output to clear a failure.
- Missing hardware is a `pytest.skip(...)`, not an `xfail`.
- Use the `distributed_setup` fixture for `fastvideo.distributed` tests. Without
  it, call `cleanup_dist_env_and_memory()` or the next test in the worker breaks.
- Gate new `nightly/` tests on `FASTVIDEO_TEST_NIGHTLY=1` so a plain
  `pytest fastvideo/tests/` stays fast.
- CPU-only tests can import GPU backends transitively: `vmoba.py` and `sla.py`
  import `fastvideo_kernel`, which fails without a GPU
  (`RuntimeError: 0 active drivers`). Stub it or run in the CI container.

## CI wiring

A new test file is not automatically run:

- `.buildkite/scripts/unit_test.sh` collects some directories whole (for example
  `api/`, `contract/`, `loader/`, `pipelines/`, `stages/`, `attention/`, and
  `train/` except `train/models/` and `train/methods/`) with `-m "not gpu"`.
  For `distributed/`, `training/`, `inference/`, `layers/`, and `modal/` it
  names individual files.
- GPU lanes are `.buildkite/scripts/lanes/*.sh`; some name their files.
- `mlx/` tests are listed one by one in both jobs of
  `.github/workflows/ci-macos-mlx.yml`.
- `contract/test_ci_test_collection.py` catches an uncollected **directory**, not
  a new file in a directory that is listed file by file.

`modal/` helpers are dormant; do not route CI to them. Lane scripts hold no
Slurm host policy or credentials.
