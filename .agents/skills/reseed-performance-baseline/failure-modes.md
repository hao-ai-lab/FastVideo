# Re-seed performance baseline: failure modes

## Failure modes and handling

- **`HF_API_KEY` unset.** Stop before upload. Do not create an untracked
  process that appears to have reseeded but never reached HF.
- **Source result does not match target.** Stop. The wrong benchmark or GPU
  would poison a separate baseline.
- **Source batch is internally inconsistent.** Stop if any source regresses
  against the source batch median by more than `max_intra_batch_regression`.
  Ask for cleaner sources or a reviewed explanation before continuing.
- **Too few source records to move the median.** Continue only after making
  clear that one or two records may not immediately move an existing last-5
  median. This warning does not block a first v2 calibration seed for an exact
  identity with no eligible baseline yet.
- **The source results are noisy or suspicious.** Stop. Reseeding amplifies
  those measurements into the baseline, so they must be reviewed first.
- **HF sync fails.** Stop for destructive reseeds. A stale or empty sync can
  make the old baseline look missing.
- **The exact v2 identity already has an eligible baseline.** Stop. The
  `CALIBRATION_NEEDED` artifact is stale; use the reviewed baseline-shift path
  instead of the first-seed utility.
- **The workload/variant/version trusts another recipe.** Stop. The source is
  stale relative to the current recipe cohort and must not bypass
  `RECIPE_MISMATCH` by creating a second trusted recipe.
- **The staging root already has a prepared seed for the exact identity.**
  Stop and reuse, upload, or explicitly clean that preparation. Do not prepare
  another copy of the same measurement.
- **The conditional Hub commit loses its parent race.** Stop without retrying.
  Keep the preparation, refresh and review the new remote state, then request
  a new explicit `upload` only if the seed is still valid.
- **Candidate still violates fixed thresholds.** Report that this skill only
  handles the rolling HF baseline; update benchmark JSON thresholds in code
  review if maintainers accept the new absolute limit.
- **The user aborts at either confirmation.** Leave the backup and prepared
  records on disk. Nothing should be uploaded.
- **The user declines cleanup.** Keep `/tmp/perf-tracking`, the prepared seed
  records under `/tmp/performance_reseed_prepared`, the source download
  directory if any, and `/tmp/performance_reseed_backup/<...>` in place for
  audit/debugging.
- **A bad seed was uploaded.** Use the backup and HF history to identify the
  uploaded file, then remove or supersede it with an explicitly reviewed
  corrective record. Do not silently rewrite unrelated history.
