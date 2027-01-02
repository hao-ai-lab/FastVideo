---
name: seed-ssim-references
description: Publish the first reference video or latent for a new SSIM test to FastVideo/ssim-reference-videos. Use when a fastvideo/tests/ssim/test_*_similarity.py has no references yet for the GPU it must pass on.
---

# Seed SSIM references

A test compares only against the folder for the GPU it runs on
(`<GPU>_reference_videos`). The CI SSIM lane runs on GB200, so CI needs
`GB200_reference_videos`; references made on Modal L40S do not satisfy it.

Uploading needs `HF_API_KEY`, `HUGGINGFACE_HUB_TOKEN`, or `HF_TOKEN` with write
access.

## A person decides

- Whether to spend the GPU run.
- That every new video or image looks right, or for a `.pt` latent that the shape,
  NaN/Inf, mean, standard deviation, and recorded prompt are right. Upload only
  after their explicit yes.

## Never overwrite while seeding

- List what already exists first. `upload` treats a failed file listing as an
  empty repository, so its overwrite guard alone is not enough:

  ```bash
  python -c 'from huggingface_hub import HfApi; print([f for f in HfApi().list_repo_files("FastVideo/ssim-reference-videos", repo_type="dataset") if "/<model_id>/" in f])'
  ```

- If the target folder has files, stop: this is a re-seed
  (`reseed-ssim-references`). Do not pass `--force` here.
- Always pass `--model-id` to `upload`; without it the whole device folder goes.

## GB200 (what CI compares)

The documented route is bootstrap mode (`docs/contributing/testing.md`): a
maintainer starts the Buildkite SSIM job with
`FASTVIDEO_SSIM_BOOTSTRAP_MODE=1`, missing references upload under `drafts/`,
and after review:

```bash
python fastvideo/tests/ssim/reference_videos_cli.py promote-draft \
  --quality-tier default --device-folder GB200_reference_videos \
  --model-id <model_id>
```

## L40S (manual Modal run)

The commit must be pushed. `IMAGE_VERSION` defaults to `latest`, so set it. The
run is expected to fail on the missing reference after writing its output.

```bash
IMAGE_VERSION=py3.12-latest modal run fastvideo/tests/modal/ssim_test.py \
  --git-repo="$(git config --get remote.origin.url)" \
  --git-commit="$(git rev-parse HEAD)" \
  --hf-api-key="$HF_API_KEY" --test-files=<test_file> \
  --sync-generated-to-volume --generated-volume-subdir=<subdir> \
  --skip-reference-download --no-fail-fast

mkdir -p <scratch>/out
modal volume get --force hf-model-weights \
  ssim_generated_videos/default/<subdir>/generated_videos <scratch>/out
python fastvideo/tests/ssim/reference_videos_cli.py copy-local \
  --device-folder L40S_reference_videos \
  --generated-dir <scratch>/out/generated_videos/L40S_reference_videos \
  --reference-dir <scratch>/L40S_reference_videos
python fastvideo/tests/ssim/reference_videos_cli.py upload --quality-tier default \
  --reference-dir <scratch>/L40S_reference_videos --model-id <model_id>
```

Use an empty `<scratch>` directory so nothing stale is uploaded.
