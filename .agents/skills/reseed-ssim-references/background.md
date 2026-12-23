# Re-seed SSIM references: background

## Purpose

Replace the existing SSIM reference videos for a single `(test_file, model_id)`
pair on the HF dataset (`FastVideo/ssim-reference-videos`). This is **destructive**
on HF — the old refs are overwritten — so the skill always:

1. Confirms intent with a one-liner the user has to type.
2. Downloads the existing refs as a local, timestamped backup.
3. Regenerates through the manual legacy Modal L40S maintenance path.
4. Pauses for a side-by-side eyeball of backup vs new mp4s.
5. Uploads with `--force`, scoped to the single `--model-id`.
6. Reminds the user to keep the backup until the PR lands.

Pairs with `seed-ssim-references`, which is the inverse (first-time seeding
only, refuses to overwrite). Re-seeding is intentionally a separate, more
ceremonial operation because mistakenly clobbering production refs is much
harder to recover from than failing closed.

## Design notes (for future skill maintainers)

- Per-`model_id` scope is mandatory. The dataset houses many model subtrees;
  re-seeding the wrong one is hard to undo without backup.
- `default` tier only; `full_quality` is a separate, deliberate operation
  with different params and ~doubled runtime, and isn't what CI gates on.
- The skill deliberately does **not** pass `--skip-reference-download` to
  Modal so we get pre-reseed SSIM numbers for the PR. The `seed`-skill
  passes it because no refs exist yet; for re-seed, refs do exist and
  exposing the comparison is informative.
- The two-token confirm (`confirm reseed`, then `upload`) is intentional.
  Re-seeding is high-blast-radius and should not be one-keystroke.
- The backup directory is plain mp4s + `PROVENANCE.txt`. No HF metadata is
  preserved; the restore path uses `reference_videos_cli.py upload
  --reference-dir` which doesn't need it.

## References

- `.agents/skills/seed-ssim-references/SKILL.md` — the first-time seed
  skill this one parallels. Read it for the Modal flag rationale shared
  between the two flows.
- `fastvideo/tests/ssim/AGENTS.md` — directory rules, including the PR
  expectations for any reference-video change (rationale, before/after
  SSIM, source commit/model/backend).
- `fastvideo/tests/ssim/reference_videos_cli.py` — `copy-local`, `upload`
  (with `--model-id`, `--force`), `download`. The overwrite guard at
  `upload_reference_videos` is the safety net this skill leans on.
- `fastvideo/tests/modal/ssim_test.py` — Modal orchestrator;
  `--sync-generated-to-volume`, `--generated-volume-subdir`,
  `--skip-reference-download`, `--no-fail-fast`.

## Changelog

| Date | Change |
|------|--------|
| 2026-05-02 | Initial version. Sister skill to `seed-ssim-references`, scoped to single `(test_file, model_id)` re-seeds, with mandatory backup and two-token confirm. |
