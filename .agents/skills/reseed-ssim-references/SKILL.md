---
name: reseed-ssim-references
description: Re-seed HF reference videos for a single existing SSIM test on Modal L40S. Always backs up current refs locally first, regenerates on Modal, pauses for the user to eyeball before-vs-after quality, then overwrites the targeted model subtree on `FastVideo/ssim-reference-videos` with `--force`. Use when an intentional code change (model port fix, attention backend swap, kernel upgrade, hyperparameter change) has invalidated existing refs and they need to be regenerated. Pairs with `seed-ssim-references`, which is for first-time seeding only.
---

# Re-seed SSIM Reference Videos

## Purpose

Overwrite the references on `FastVideo/ssim-reference-videos` for one
`(test_file, model_id)` pair. This is destructive, so: typed confirmation,
local backup, regenerate on Modal L40S, side-by-side review, then `--force`
upload scoped to that `--model-id`.

## When to use

- An intentional code change (model port fix, kernel upgrade, attention
  backend swap, hyperparameter change in the test itself) has shifted the
  expected SSIM output and the existing refs no longer represent the new
  ground truth.
- A test is failing in CI **for the right reason** (the new code is correct,
  the old refs are stale).

## When not to use

- A test is failing for the **wrong** reason (the port is buggy, not the
  refs). Fix the port; re-seeding hides the bug.
- A brand-new test that has no refs on HF yet. Use `seed-ssim-references`.
- "Just to clean up drift" without a concrete code change to point at. The
  PR description has to justify *why* refs changed; without a concrete
  change, there's nothing to write.

## Inputs

| Parameter | Required | Description |
|-----------|----------|-------------|
| `test_file` | Yes | Path to the SSIM test, e.g. `fastvideo/tests/ssim/test_matrixgame2_similarity.py`. Validated against `fastvideo/tests/ssim/test_*_similarity.py`. |
| `model_id` | Yes | Single model id from the test's `*_MODEL_TO_PARAMS`, e.g. `Matrix-Game-2.0-Diffusers-Base`. Re-seed runs are **per model**. For multi-model tests, invoke the skill once per model. |
| `intent_rationale` | Yes | One-line explanation of *why* refs are being regenerated (e.g. "Relax FA-2 head_size whitelist to include 80 — matrix_game now uses FLASH_ATTN instead of TORCH_SDPA"). Recorded in the backup directory and reused in the PR description. |

Hardcoded:

- Modal GPU: **L40S**. This is a manual reference-maintenance target, not the
  active Slurm CI compute path; changing the SKU also changes the historical
  `L40S_reference_videos` contract.
- Quality tier: **`default`**. `full_quality` is a separate, deliberate
  operation.
- HF repo: `FastVideo/ssim-reference-videos` (override via
  `FASTVIDEO_TEST_SSIM_REFERENCE_HF_REPO`).
- Device folder: `L40S_reference_videos`.

## Prerequisites

The user has confirmed:

- `modal` CLI authenticated.
- `hf` CLI authenticated, **and** `HF_API_KEY` (or `HUGGINGFACE_HUB_TOKEN` /
  `HF_TOKEN`) exported with **write** access to
  `FastVideo/ssim-reference-videos`.
- The current branch's code is the change that motivated the re-seed (i.e.
  `git rev-parse HEAD` is the commit that intentionally invalidated refs).

Fail fast if any of these are missing.

## Steps

### 1. Validate inputs and confirm intent

- Verify `test_file` exists and matches `fastvideo/tests/ssim/test_*_similarity.py`.
- Grep the file for `*_MODEL_TO_PARAMS` and assert `model_id` is one of its
  keys. If the file has only a single hardcoded model, accept that model id
  as the only valid value.
- Print the rationale and ask the user to type **`confirm reseed`** (not just
  `y` — make it deliberate):

  > About to RE-SEED references for model `<model_id>` from test `<test_file>`.
  > This will OVERWRITE existing refs on
  > `FastVideo/ssim-reference-videos/reference_videos/default/L40S_reference_videos/<model_id>/`
  > after backup + Modal regen + eyeball.
  >
  > Reason: `<intent_rationale>`
  > HEAD: `<git rev-parse --short=12 HEAD>`
  >
  > Reply `confirm reseed` to proceed, anything else to abort.

  Stop until the user types exactly `confirm reseed`. Anything else aborts
  with no side effects.

### 2. Back up existing refs

Always required. The backup is the only graceful path back if anything goes
wrong later.

```bash
SHORT_COMMIT=$(git rev-parse --short=12 HEAD)
TIMESTAMP=$(date -u +%Y%m%d_%H%M%S)
MODEL_SAFE=$(echo "<model_id>" | tr '/' '_')
BACKUP_DIR="ssim_reseed_backup/${TIMESTAMP}_${SHORT_COMMIT}_${MODEL_SAFE}"
mkdir -p "$BACKUP_DIR"

hf download \
    --repo-type dataset FastVideo/ssim-reference-videos \
    --include "reference_videos/default/L40S_reference_videos/<model_id>/**" \
    --local-dir "$BACKUP_DIR"

mp4_count=$(find "$BACKUP_DIR" -name "*.mp4" | wc -l)
echo "Backup mp4 count: $mp4_count"
[ "$mp4_count" -gt 0 ] || {
    echo "ERROR: backup is empty for <model_id>. Either the model id is wrong"
    echo "or there are no existing refs (use seed-ssim-references instead)."
    exit 1
}

# Provenance — used in the PR description
cat > "$BACKUP_DIR/PROVENANCE.txt" <<EOF
test_file: <test_file>
model_id: <model_id>
head_commit: $(git rev-parse HEAD)
timestamp_utc: $(date -u +%FT%TZ)
reason: <intent_rationale>
EOF
```

If the `hf download` produces zero mp4s, abort — the user has either picked a
non-existent `model_id` or there are no refs yet (in which case
`seed-ssim-references` is the right tool).

### 3. Regenerate on Modal L40S

Mirror CI's exact env recipe so the regenerated refs are byte-comparable to
what CI will produce on the same commit. Two differences from CI:

1. **Pass the same env prefix CI uses** (`IMAGE_VERSION`, `BUILDKITE_*`) — see
   `.buildkite/pipeline.yml` and `.buildkite/scripts/pr_test.sh`.
   Without this, `ssim_test.py` resolves a different GHCR image tag
   (default is `latest`, CI is `py3.12-latest`). **Mismatched
   image or env is the most common source of SSIM drift between reseed and
   CI runs.**
2. **Do not pass `--skip-reference-download`**. Letting the test fetch the
   existing refs and run the full SSIM compare gives "before" SSIM numbers
   for the PR description, and the test still produces the new mp4s
   regardless of whether the comparison passes or fails.

```bash
SUBDIR="${TIMESTAMP}_${SHORT_COMMIT}"

IMAGE_VERSION="py3.12-latest" \
BUILDKITE_REPO="$(git config --get remote.origin.url)" \
BUILDKITE_COMMIT="$(git rev-parse HEAD)" \
BUILDKITE_PULL_REQUEST="${BUILDKITE_PULL_REQUEST:-false}" \
modal run fastvideo/tests/modal/ssim_test.py \
    --git-repo="$(git config --get remote.origin.url)" \
    --git-commit="$(git rev-parse HEAD)" \
    --hf-api-key="$HF_API_KEY" \
    --test-files="<test_file>" \
    --sync-generated-to-volume \
    --generated-volume-subdir="$SUBDIR" \
    --no-fail-fast
```

Capture the printed `modal volume get ...` hint — its `<SUBDIR>` matches
`$SUBDIR` and is needed for step 4. Capture the SSIM numbers from the test
output (or from the JSON next to the generated mp4) for the PR description.

### 4. Download generated videos

```bash
modal volume get --force hf-model-weights \
    ssim_generated_videos/default/"$SUBDIR"/generated_videos \
    ./generated_videos_modal/default
```

After this, the new mp4s live at:

```
./generated_videos_modal/default/generated_videos/L40S_reference_videos/<model_id>/<backend>/<prompt>.mp4
```

`--force` is required when `./generated_videos_modal/default` already exists
from a prior run; safe on the first run too.

### 5. PAUSE — user reviews quality side-by-side

First run the two comparisons in [compare.md](compare.md).

Then stop and tell the user:

> Old refs backed up to `$BACKUP_DIR`.
> New videos in `./generated_videos_modal/default/generated_videos/L40S_reference_videos/<model_id>/`.
>
> Open both in a video player. Confirm the new videos:
>   1. Look correct (no obvious artifacts, no black/static frames).
>   2. Are *intentionally* different from the backup in the way described
>      in `<intent_rationale>` (e.g. slight numerical drift only, not a
>      different scene / different motion / corrupted output).
>
> Reply **`upload`** to overwrite HF, anything else to abort.
> Aborting leaves the backup and new videos on disk for inspection — nothing
> on HF changes.

Do not proceed until the user types exactly `upload`. If they abort, leave
everything on disk and stop here.

### 6. Copy into the local reference layout

Same as `seed-ssim-references` step 5:

```bash
python fastvideo/tests/ssim/reference_videos_cli.py copy-local \
    --quality-tier default \
    --device-folder L40S_reference_videos \
    --generated-dir ./generated_videos_modal/default/generated_videos/L40S_reference_videos
```

Result: `fastvideo/tests/ssim/reference_videos/default/L40S_reference_videos/<model_id>/<backend>/<prompt>.mp4`.

### 7. Upload with `--force`, scoped to `--model-id`

The `--force` flag is what makes this skill different from `seed-ssim-references`.
Always pair it with `--model-id` so a typo cannot accidentally overwrite a
neighboring model's refs.

```bash
python fastvideo/tests/ssim/reference_videos_cli.py upload \
    --quality-tier default \
    --device-folder L40S_reference_videos \
    --model-id "<model_id>" \
    --force
```

The CLI's overwrite guard refuses without `--force`; with `--force` it
overwrites only files under
`reference_videos/default/L40S_reference_videos/<model_id>/`.

### 8. Report success and retention guidance

Follow [report.md](report.md): the HF path overwritten, the backup directory,
the new SSIM numbers, the restore command, and the PR checklist. Do **not**
auto-rerun the SSIM test — the user does that as part of the PR.

## Other files

- [compare.md](compare.md): the backup-versus-new commands for step 5.
- [report.md](report.md): step 8, including the restore command.
- [failure-modes.md](failure-modes.md): read when any step fails.
- [background.md](background.md): design notes, source files, changelog.
- [../seed-ssim-references/modal-run.md](../seed-ssim-references/modal-run.md):
  why the Modal env and flags are what they are.
