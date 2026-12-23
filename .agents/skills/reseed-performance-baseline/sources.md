# Re-seed performance baseline: source results (step 1)

### 1. Validate the target and source results

Normalize `source_results` to a list. If the user passes a single
`source_result`, treat it as a one-element `source_results` list and report
that a single record may not move the last-5 median immediately.

If any source result is a Buildkite artifact URL, download it first into a
local scratch directory under `/tmp/performance_reseed_source/` and use the
downloaded JSON path for the rest of the workflow. If the agent cannot access
the artifact because Buildkite authentication is missing, ask the user to
download the artifact manually and provide the local path.

Prefer the normalized Buildkite artifact emitted by `compare_baseline.py`:

```text
perf_reports/results/normalized_perf_*.json
```

That file is already in the HF tracking schema. Load each normalized JSON
directly:

```python
import json

with open(source_result, encoding="utf-8") as f:
    record = json.load(f)
```

Classify the source batch before continuing:

- **Legacy source records** have no v2 exact identity fields. Stop if any
  normalized record's `model_id` or `gpu_type` does not match the requested
  `model_id` and `gpu_type`.
- **V2 source records** have exact identity fields. Stop unless every source
  record has all six comparable identity fields and they are identical across
  the batch: `workload_id`, `variant_id`, `benchmark_version`,
  `hardware_profile_id`, `software_profile_id`, and `recipe_fingerprint`.
  Do not fall back to legacy `(model_id, gpu_type)` matching for v2 records.

The source records may have `success: false` when they came from failed
rolling baseline comparisons. That is expected; only the reviewed reseed
records become new `success: true` baseline records after explicit approval.
For a first v2 baseline seed, the source records must instead be successful
scheduled-main full-suite `CALIBRATION_NEEDED` normalized artifacts. Reject PR,
local, direct-run, non-main-branch, or non-full-suite calibration artifacts as
seed sources.

Sort validated source records by their original `timestamp` ascending before
preparing the seed records. If a source timestamp is missing or unparsable,
preserve input order for those records and print a warning. This makes the
fresh reseed timestamps deterministic and makes it clear which records enter
the last-5 window when more than 5 source JSONs are provided.

Check that `HF_API_KEY` is exported. The sync path may be public, but the
upload path requires write access.

### 1a. Check source batch consistency

Before syncing or preparing uploads, reject source batches that are internally
inconsistent. Use the same metric direction as `compare_baseline.py`:

- Lower is better: `latency`, `memory`, `text_encoder_time_s`, `dit_time_s`,
  `vae_decode_time_s`.
- Higher is better: `throughput`.

For each metric with at least two non-null source values:

1. Compute the source batch median.
2. For lower-is-better metrics, compute `(source_value - batch_median) / batch_median`.
3. For `throughput`, compute `(batch_median - source_value) / batch_median`.
4. Stop if any source record regresses against the batch median by more than
   `max_intra_batch_regression`.

Default `max_intra_batch_regression` to `0.05`. Print a table with per-source values, batch median, and
worst intra-batch regression.

This check prevents uploading a mixed batch where one JSON is materially
slower or faster than the others. If the batch fails this check, ask the user
to provide a cleaner batch or explicitly investigate the variance. Do not
silently drop outliers unless the user gives a concrete reviewed reason and a
new source list.

### 1b. How to obtain source results from CI

The performance CI exports normalized source results for failed rolling
baseline comparisons when `compare_baseline.py` ran. The preferred artifacts
come from:

```text
perf_reports/results/normalized_perf_*.json
```

The normal operator flow is:

1. Open the failed Buildkite performance job or several reruns of the same
   benchmark after the accepted environment shift.
2. Download the `normalized_perf_*.json` artifacts for the target benchmark.
3. Pass all reviewed local paths or artifact URLs as `source_results`.

Do not scrape the Markdown performance summary to reconstruct JSON. The
normalized JSON artifacts are the only supported source of truth for reseed
metrics and provenance. Raw `fastvideo/tests/performance/results/perf_*.json`
artifacts are not accepted by this skill. If no normalized JSON artifact is
present, that run is not a valid source for baseline reseeding.
