# Review rules

Human and automated reviewers use this file to judge a FastVideo PR. It says
what a serious failure looks like, what to check when a risky area changes,
what evidence to expect, and what to skip because CI covers it.

## Serious failures

Block a PR for any of these. Each has happened here.

- **Wrong output.** Masked FlashAttention ignored an integer mask or scale
  (#2080); a partial causal Wan mask attended past the block end (#1976); Wan
  I2V DMD conditioning broke under sequence parallelism (#1844); image format
  or filename was ignored (#1915, #2044); `disable_autocast` was ignored
  (#2056); a merged LoRA checkpoint used internal names and failed a strict
  diffusers load (#2070).
- **Crashes and broken installs.** The LoRA wrapper crashed with no adapter
  (#2028); Ray `/health` raised `AttributeError` (#2090); FA4 varlen got an
  unexpected keyword argument (#2043); equivalent checkpoint paths selected
  different configs (#1997); preprocessing called a removed torchvision
  function (#2068); an optional Quack import broke the module (#2049).
- **Deadlocks, hangs and leaks.** An idle-slot audio decode error could hang
  rank 0 (#2108); a cancelled streaming request broke later jobs on the same
  worker (#1848); regional compile hit the recompile limit (#1942);
  preprocessing kept every decoded video in memory (#2069).
- **Lost data or checkpoints.** `ParquetDatasetWriter` overwrote shards across
  flushes (#1922); LoRA lifecycle updates lost CPU-backed NVFP4 weights
  (#2076); FSDP LoRA replicas were not synchronized (#1666).
- **Broken builds and gates.** Kernel build defaults or arch gates were wrong
  (#2064, #2062, #2112); a runtime gate checked the import instead of the
  installed kernel (#2067); a kernel version stayed unchanged while its
  interface changed, so CI used an old build (#2111).
- **Contract drift.** Streaming ended with the wrong reason or dropped
  malformed frames instead of sending `invalid_message` (#2072, #2073); serving
  did not advertise what it could do (#2085).

## Area checks

- **Workflows, Mergify, merge gate** (`.github/workflows/`, `.github/mergify.yml`,
  `.github/scripts/`, `.buildkite/`): a change must not weaken or bypass the
  check that judges it. Required checks must still exist for every path filter;
  Mergify mirrors the `ci-macos-mlx.yml` paths. Fork code must never run with
  repository secrets (#2111, #2059).
- **Publishing and dependencies** (`pyproject.toml`, `fastvideo/version.py`,
  `scripts/release/`, publish workflows): a version change must go through
  `scripts/release/release.py`, both version files (`pyproject.toml` and
  `fastvideo/version.py`) must agree, and the pinned `fastvideo-kernel` must
  already be on PyPI. See `docs/contributing/releasing.md` for the release
  steps. Check dependency pins against the code that uses them (#2068, #1791,
  #2049).
- **Kernels, attention, quantization** (`fastvideo-kernel/`,
  `fastvideo/attention/`, `fastvideo/layers/quantization/`): gate on the
  installed kernel and target arch, not an import (#2067, #2043, #2112).
  Validate tensor shapes and bounds before launch (#2108). A "bit-identical"
  claim needs a test comparing both paths (#2052, #2049); approximate paths
  must be opt-in and off by default (#2046, #2107).
- **Distributed and sequence parallelism** (`fastvideo/distributed/`,
  `fastvideo/models/dits/minimax_h3_fusions/`): take the device from the rank,
  never hardcode CUDA (#1988, #1932, #2053). Every rank must reach every
  collective; a rank-local error must not skip a gather (#2108). Check the SP
  sharding invariants (#1862, #1844).
- **Checkpoints and LoRA** (`fastvideo/models/loader/`, `fastvideo/layers/lora/`,
  `fastvideo/pipelines/lora_pipeline.py`, `fastvideo/train/entrypoint/`,
  `scripts/checkpoint_conversion/`): test a strict diffusers round trip (#2070),
  adapter set/change/clear at runtime including no adapter (#2028), and packed
  NVFP4 weight lifecycle (#2076, #1876). Normalize local and Hub paths before
  lookup (#1997).
- **Serving and streaming** (`fastvideo/entrypoints/`,
  `docs/design/server_contracts/`): update the contract doc in the same PR
  (#2072, #2073, #2085). Validate parameters before creating directories or
  saving uploads (#1916). Check `/health` for every executor backend (#2090).
- **Datasets and preprocessing** (`fastvideo/dataset/`,
  `fastvideo/pipelines/preprocess/`): check per-item memory growth (#2069),
  shard naming across flushes (#1922), and fallbacks when a dependency is
  missing (#2068).
- **Training** (`fastvideo/train/`, `fastvideo/training/`): the two stacks
  coexist; do not migrate between them without an explicit ask. Check
  checkpoint save/resume and replica sync (#1716, #1666, #1984), masks (#1976)
  and RoPE fps (#1892).
- **Review rules and policy** (`REVIEW.md`, `MAINTAINERS.md`,
  `.github/CODEOWNERS`, `CONTRIBUTING.md`, `SECURITY.md`,
  `fastvideo/tests/contract/`): a change here changes who reviews what or
  weakens a contract test. Both maintainers must agree.

## Evidence to expect

- Exact commands and output, not "tests pass". For GPU paths, name the GPU and
  what ran; say what was not run.
- A regression test that fails before the fix and passes after (#2011, #2049,
  #2108).
- For performance PRs: before/after numbers, and whether output is
  bit-identical or approximate and opt-in (#2046, #2052, #2093).
- For contract changes: the doc diff in the same PR (#2072, #2073). For kernel
  changes: a build and test on the target arch, or which arch was not tested
  (#2112).

## What to skip

For files the pre-commit hooks cover, CI already checks formatting, lint,
types, spelling, Markdown, workflow syntax, filename spaces, test collection,
the title tag, labels and merge conflicts. Do not comment on those or restate a
CI failure. The hooks exclude some paths; see the `exclude` list in
`.pre-commit-config.yaml`. For excluded files, check lint, types and workflow
syntax by hand. Do not flag pre-existing problems the PR did not introduce; tag
them `pre-existing` if they matter.

## Comment limits

- At most three minor or nit comments per review. Keep the three most useful or
  leave them out.
- Every finding needs a file, a line and a concrete failure scenario. Do not
  guess from a name.
- Start the summary with the number of blocking findings, and say plainly when
  there is nothing to fix.
