---
name: reseed-performance-baseline
description: Re-seed the HF performance-tracking baseline for an intentional runtime, dependency, environment-caused benchmark shift, or reviewed v2 calibration using one or more reviewed normalized performance JSONs. Use when performance CI fails because metrics such as latency, throughput, component time, or peak memory changed for an accepted reason and the rolling median baseline in FastVideo/performance-tracking must be advanced, or when a new v2 exact comparable identity needs its first approved baseline. The workflow backs up existing history under /tmp, validates all source JSONs for the same legacy (model_id, gpu_type) target or the same v2 exact identity, rejects internally inconsistent source batches, uploads one success=true baseline record per accepted source JSON, and offers to clean local temp state after a successful upload.
---

# Re-seed Performance Baseline

## Purpose

Advance the rolling performance baseline in the HF dataset
`FastVideo/performance-tracking` from a reviewed batch of normalized
performance JSONs: one new `success=true` record per accepted source. Use it
only for an intentional, reviewed shift, never to hide a regression. How the
rolling median works and how many records move it:
[background.md](background.md).

Never upload without the two exact replies in steps 4 and 6.

## When to use

- A PR or main run failed the rolling performance comparison by more than the
  allowed regression threshold, and maintainers agree the shift is caused by
  an intentional runtime, dependency, hardware image, or benchmark environment
  change rather than a FastVideo logic regression.
- One or more shifted source result JSONs have been reviewed and accepted, and
  the operator wants to use those exact reviewed results to advance the rolling
  baseline.
- The source batch is internally consistent: no provided source JSON regresses
  against the batch median by more than the configured tolerance.

## When not to use

- The benchmark failure might be a real code regression. Fix or investigate
  the code path first.
- The fixed benchmark thresholds in
  `.buildkite/performance-benchmarks/tests/*.json` are too low. Those are a
  separate gate from the rolling HF baseline and may need a code review change.
- There is no clear source run, commit, and rationale. Baseline history is a
  production signal; do not edit it without provenance.
- The provided source JSONs disagree materially with each other. Rerun or
  investigate instead of uploading a noisy reseed batch.

## Inputs

| Parameter | Required | Description |
|-----------|----------|-------------|
| `model_id` | Legacy required; v2 inferred | Benchmark id, e.g. `wan-t2v-1.3b-2gpu`. This maps to the HF subdirectory after `sanitize(model_id)`. For v2 records, use the `model_id` from each source artifact only as the upload directory; comparison is by exact identity. |
| `gpu_type` | Legacy required; v2 inferred | Exact GPU device string from the performance record, e.g. the L40S device name emitted by CI. V2 hardware matching uses `hardware_profile_id`; preserve `gpu_type` as display metadata. |
| `source_results` | Yes | One or more local paths or Buildkite artifact URLs for accepted shifted performance JSONs. Prefer normalized `normalized_perf_*.json` artifacts emitted by `compare_baseline.py`. Accept `source_result` as an alias only for a single JSON. |
| `max_intra_batch_regression` | No | Maximum allowed regression of any source JSON against the source batch median. Default: `0.05` (5%). |
| `intent_rationale` | Yes | One-line explanation for why the baseline shift is legitimate. This is written into provenance and should be reused in the PR. |

Hardcoded defaults:

- HF repo: `FastVideo/performance-tracking` (`HF_REPO_ID` override is
  supported by the code, but use the default unless the user explicitly asks).
- Local sync root: `/tmp/perf-tracking` (`PERFORMANCE_TRACKING_ROOT` override
  is supported).
- Prepared-record staging root: `/tmp/performance_reseed_prepared`
  (`PERFORMANCE_RESEED_STAGING_ROOT` override is supported). Keep it separate
  and non-nested from the sync root.
- Backup root: `/tmp/performance_reseed_backup`.
- Download scratch root for source artifact URLs: `/tmp/performance_reseed_source`.
- Baseline window: last 5 `success=true`, `baseline_eligible=true` records
  for the same legacy `(model_id, gpu_type)` target or the same v2 exact
  comparable identity.
- Reseed count: dynamic. Upload exactly one accepted seed record per validated
  source JSON.

## Steps

Read the file named in a step before doing that step. Every stop condition in it
applies.

### 1. Validate the target and source results

[sources.md](sources.md). Check that `HF_API_KEY` is exported. Stop on a target
or identity mismatch, or when a source regresses against the batch median by
more than `max_intra_batch_regression` (default 0.05). Never drop an outlier on
your own.

### 2. Back up, then 3. compute the shift

[backup-and-compare.md](backup-and-compare.md). Back up the existing records
under `/tmp` before preparing anything, then show old and candidate medians.

### 4. Confirm intent

Require an explicit confirmation phrase before preparing the upload:

> About to RE-SEED performance baseline for `<target description>`.
> This will upload `<N>` new `success=true` records to
> `FastVideo/performance-tracking/<sanitize(model_id)>/` or the source
> artifact's v2 model directory, one per accepted source JSON.
>
> Reason: `<intent_rationale>`
> Source results: `<source_results>`
> Reseed record count: `<N>`
> Max intra-batch regression: `<threshold>`
> Note: these records come from a reviewed source batch and are intended to
> move the rolling median to the accepted runtime profile. They are not
> ordinary main-branch persistence.
> HEAD: `<git rev-parse --short=12 HEAD>`
> Backup: `<BACKUP_DIR>`
>
> Reply `confirm performance reseed` to proceed, anything else to abort.

Do not continue unless the user types exactly `confirm performance reseed`.

### 5. Create the accepted seed records

[seed-records.md](seed-records.md). First v2 baselines use
`fastvideo/tests/performance/seed_baseline.py`; legacy targets and accepted
shifts build records by hand from the allowlist described there.

### 6. Pause before upload

Print:

- Backup directory path under `/tmp`.
- Prepared local record paths under `PERFORMANCE_RESEED_STAGING_ROOT`.
- Prepared upload-manifest path under the identity reservation.
- HF paths that will receive the new records.
- Old rolling medians.
- Source batch medians, source batch spread, reseed count, and candidate
  medians.
- Rationale.

Ask the user to reply exactly `upload`. Anything else aborts and leaves the
prepared records plus backup on disk.

### 7. Upload only the scoped records

[upload.md](upload.md). Never bulk upload the tracking or staging root, and do
not retry a failed upload automatically.

### 8. Report outcome and offer cleanup

[report-and-cleanup.md](report-and-cleanup.md). Delete nothing unless the user
replies exactly `cleanup reseed temp`.

## Other files

- [failure-modes.md](failure-modes.md): read when any step fails or looks off.
- [background.md](background.md): rolling-median behavior, source files,
  changelog.
