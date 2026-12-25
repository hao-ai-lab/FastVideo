---
name: reseed-ssim-references
description: Replace the SSIM references of an existing test on FastVideo/ssim-reference-videos after an intentional output change. Destructive. Use when SSIM fails because the expected output really changed, not because the code is wrong.
---

# Re-seed SSIM references

This overwrites what every later run is compared against. One `model_id` at a
time, and only the device folder whose output changed (CI compares
`GB200_reference_videos`).

## A person decides

- The change that moved the output is intentional and they can name it. If the
  new output is wrong, fix the code instead.
- They type `confirm reseed` after seeing the model id, device folder, HEAD, and
  reason.
- They watch old and new side by side and reply `upload`. Anything else aborts.

## Back up first, always

```bash
hf download --repo-type dataset FastVideo/ssim-reference-videos \
  --include "reference_videos/default/<GPU>_reference_videos/<model_id>/**" \
  --local-dir <backup_dir>
find <backup_dir> -name '*.mp4' -o -name '*.pt' -o -name '*.png' | wc -l
```

A count of zero means a wrong id or folder, or nothing to re-seed. Stop. Keep the
backup until the PR lands and CI is green.

## Generate on the matching GPU

Bootstrap drafts only cover missing references, so for an existing GB200
reference run the test on a GB200 with `FASTVIDEO_FA4=1`, unless the test pins
another backend. Outputs land in
`fastvideo/tests/ssim/generated_videos/default/GB200_reference_videos/`. Move
`<model_id>/` there aside before the run: `upload` sends everything in it,
including outputs left by earlier runs that nobody reviewed. For L40S
use the Modal commands in `seed-ssim-references` without
`--skip-reference-download`, which also prints the old-versus-new score.

## Upload

Copy into an empty scratch directory: `upload` sends the whole local
`<model_id>` folder, so a stale cache would overwrite files you did not
regenerate.

```bash
python fastvideo/tests/ssim/reference_videos_cli.py copy-local \
  --device-folder <GPU>_reference_videos --generated-dir <generated_device_dir> \
  --reference-dir <scratch>/<GPU>_reference_videos
python fastvideo/tests/ssim/reference_videos_cli.py upload --quality-tier default \
  --reference-dir <scratch>/<GPU>_reference_videos --model-id <model_id> --force
```

To restore, run the same `upload` with
`--reference-dir <backup_dir>/reference_videos/default/<GPU>_reference_videos`.
It does not delete files the bad upload added.

In the PR give the reason, commit, GPU, before and after SSIM, and the backup
location (`fastvideo/tests/ssim/AGENTS.md`).
