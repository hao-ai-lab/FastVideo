# SSIM tests

A run compares only against the references for its own GPU
(`reference_videos/<tier>/<GPU>_reference_videos/`), and the CI lane runs on
GB200. Add references with `.agents/skills/seed-ssim-references/`; replace them
with `.agents/skills/reseed-ssim-references/`.

## Authoring

- Name files `test_<feature>_similarity.py`, lowercase: the lane rejects a
  selected file that does not match `test_[a-z0-9_]+.py`.
- Set `REQUIRED_GPUS = <int>` and keep models in `*_MODEL_TO_PARAMS`:
  `ci_runner.py` discovers both and runs one subprocess per model id.
- Fix prompts, seeds, frames, and backend. Persist metrics with
  `write_ssim_results(...)`.
- A latent test with `sp_size == 1` passes
  `init_kwargs_override={"use_fsdp_inference": False}`, or it fails with
  "Inference tensors do not track version counter".
- `FASTVIDEO_SSIM_MODEL_ID=<id>` runs one model; `--ssim-full-quality` uses the
  full-quality parameters.

## PR Expectations

- Change references only for an intentional behavior change, after a person has
  watched old and new outputs. Say why, and name the GPU, commit, model, and
  backend.
- A threshold change needs before and after SSIM numbers and a reason.
- Include the exact commands and their results.
