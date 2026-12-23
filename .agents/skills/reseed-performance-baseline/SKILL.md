---
name: reseed-performance-baseline
description: Move the rolling performance baseline in FastVideo/performance-tracking for a reviewed, intentional shift, or approve the first baseline of a new v2 identity. Use when performance CI fails or reports CALIBRATION_NEEDED for an accepted reason.
---

# Re-seed a performance baseline

A v2 result is judged against the median of the last 5 successful,
baseline-eligible records with the same identity: `workload_id`, `variant_id`,
`benchmark_version`, `hardware_profile_id`, `software_profile_id`, and
`recipe_fingerprint`. An upload changes every later verdict. Legacy records
without an identity are never compared, so there is nothing to re-seed for them.

## A person decides

- The shift is intentional (runtime, dependency, hardware, environment) with a
  named cause. Never re-seed a possible regression.
- The sources are reviewed `normalized_perf_*.json` artifacts, not raw
  `perf_*.json` or numbers copied from a summary. All share one identity.
- Stop if any source is more than 5% worse than the batch median. Do not drop
  outliers yourself.
- One record per source; never repeat a measurement. One or two may not move an
  existing median.
- Fixed limits in `.buildkite/performance-benchmarks/tests/*.json` are separate.

## Back up, then show

Sync with `sync_from_hf(<root>, strict=True)` from
`fastvideo.performance.hf_store` and copy the whole tree to a backup under `/tmp`
(matching records can sit under another `model_id` directory). Do not sync with
`compare_baseline.py`, which can write records. Show the old, source, and
resulting medians. Continue only after they type `confirm performance reseed`.

## Prepare

First v2 baseline (sources must be successful scheduled-main full-suite
`CALIBRATION_NEEDED` artifacts). This only prepares:

```bash
python fastvideo/tests/performance/seed_baseline.py \
  --source-result <json> --intent-rationale "<why>" \
  --tracking-root /tmp/perf-tracking \
  --staging-root /tmp/performance_reseed_prepared
```

A shift of an existing baseline has no script. Write one record per source:

- only the fields existing records for that identity have, not the whole source;
- `success: true`, `baseline_eligible: true`, `comparison_status: "PASS"`;
- a fresh `timestamp`, because the window is ordered by it;
- a unique filename, because an existing name on the Hub is overwritten;
- the reason, in a `baseline_reseed_reason` field.

Never edit existing records.

## Upload

Show the records, target paths, and medians. Upload only after they reply
`upload`.

- First v2 baseline: `upload_prepared_seed_manifest("<manifest>")` from
  `fastvideo.tests.performance.seed_baseline` (one commit, refused if the Hub
  moved).
- Shift: `upload_record(<path>, <record>, strict=True)` from `hf_store`, one
  record at a time.

Never bulk-upload the tracking or staging directory. Stop on the first failure,
report what reached the Hub, and do not retry automatically. Delete nothing
under `/tmp` unless asked.
