# Modal run settings (seed and re-seed)

Env prefix rationale (parity with CI; see `.buildkite/pipeline.yml` and
`.buildkite/scripts/pr_test.sh`):
- `IMAGE_VERSION=py3.12-latest`: pins the Modal image tag to the same one CI
  uses. The published `py3.12-latest` and `latest` tags point at Python 3.12 /
  CUDA 12.6.3 / cu126; `py3.12-cuda12.6.3-latest` is the explicit alias for the
  same image. CUDA 13 / cu130 is available under the explicit
  `py3.12-cuda13.0.0-latest` tag. This tag policy comes from
  `infra-build-image.yml`; the unparameterized `docker/Dockerfile` build itself
  still defaults to CUDA 13 / cu130.
- `BUILDKITE_REPO`/`BUILDKITE_COMMIT`/`BUILDKITE_PULL_REQUEST`: mirror what
  Buildkite exports, and the Modal run reads the repo, commit, and PR number
  from them. `ssim_test.py` deliberately does not bake them into the image.
  `false` for `BUILDKITE_PULL_REQUEST` matches Buildkite's "non-PR build"
  sentinel.

Flag rationale:
- `--skip-reference-download`: no refs exist yet, so conftest must not try to
  pull them.
- `--no-fail-fast`: lets the test finish generation before `_assert_similarity`
  raises `FileNotFoundError: Reference video folder does not exist`. The
  expected failure is what we want — the mp4 has already been written.
- `--sync-generated-to-volume` + `--generated-volume-subdir`: copies the
  generated mp4s to the `hf-model-weights` Modal volume under
  `ssim_generated_videos/default/<SUBDIR>/generated_videos/` so we can pull
  them locally.

## Downloaded folder layout

After this, the mp4s live at
`./generated_videos_modal/default/generated_videos/L40S_reference_videos/<model_id>/<backend>/<prompt>.mp4`.
The extra `generated_videos/` level comes from the volume layout in
`_sync_generated_videos_to_volume` (`ssim_test.py`) — the command copies
`<repo>/fastvideo/tests/ssim/generated_videos/<tier>` to
`ssim_generated_videos/<tier>/<SUBDIR>/generated_videos/`, and `modal volume
get` preserves that trailing `generated_videos/` segment.
