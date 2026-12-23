# Re-seed SSIM references: report (step 8)

Print:

- The HF path that was overwritten (`<repo>/reference_videos/default/L40S_reference_videos/<model_id>/`).
- The local backup directory path.
- The new SSIM numbers from step 5.
- This restore command, in case the PR review surfaces a problem after
  upload:

  ```bash
  python fastvideo/tests/ssim/reference_videos_cli.py upload \
      --quality-tier default \
      --device-folder L40S_reference_videos \
      --model-id "<model_id>" \
      --reference-dir "$BACKUP_DIR/reference_videos/default/L40S_reference_videos" \
      --force
  ```

- This PR-description checklist (see `fastvideo/tests/ssim/AGENTS.md` →
  *Updating Reference Videos*):
  1. Source commit that produced the new refs (HEAD at re-seed time).
  2. Test command and GPU SKU (`L40S`).
  3. Before/after SSIM numbers.
  4. The `<intent_rationale>` from step 1.
  5. A note that the backup lives at `$BACKUP_DIR` and should be retained
     until CI on the PR is green.

Do **not** auto-rerun the SSIM test — the user does that as part of the PR.
