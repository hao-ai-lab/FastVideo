# Re-seed SSIM references: failure modes

## Failure modes and how to handle them

- **`HF_API_KEY` unset.** Stop before step 2.
- **Backup is empty (zero mp4s).** Stop before step 3 — the model id is
  wrong or the refs don't exist yet (use `seed-ssim-references`).
- **Modal run fails before generation.** No mp4s on the volume. Don't
  upload. Investigate the failure (test crash, OOM, partition exhaustion),
  fix, then retry from step 3. Backup is still intact.
- **Quality regressed (visual or metric).** User aborts at step 5. Backup
  retained. New videos retained on disk for inspection. Nothing on HF
  changed. Either fix the underlying code change or abandon the re-seed.
- **User confirmed `upload` but later realized the new refs are wrong.**
  Run the restore command from step 8 with the backup `--reference-dir`.
  This is exactly why the backup exists.
- **Multi-model test, only one model is being re-seeded.** Run the skill
  once per model id. The `--model-id` scope on upload guarantees the others
  are untouched.
