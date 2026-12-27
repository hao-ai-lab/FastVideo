# Wan pipelines

## Sampling boundaries

- `stages/conditioning.py` encodes `first_frame_latent` before dense TI2V or
  causal DMD sampling. Clear it for each request, and preserve VAE precision,
  normalization order, and device restoration.
- `stages/denoising.py` keeps request state in `WanDenoisingState`, never on a
  reusable stage.
- `stages/dmd.py`: the caller passes its own full training-noise
  `FlowMatchEulerDiscreteScheduler` with `DMD_TRAINING_NOISE_SHIFT` (8.0). Do
  not share the one `TimestepPreparationStage` mutates: DMD indexes the full
  timestep and sigma table.
- `stages/causal_denoising.py`: the standard and DMD causal samplers share cache
  allocation, not a sampling loop. Reset UniPC per block and caches per request;
  preserve clean-context writes and RNG ordering.

Do not change scheduler arithmetic, autocast placement, step counts, offload, or
model math as incidental cleanup. `CausalDMDDenosingStage` keeps its historical
spelling.

First-frame encode time is no longer inside `dit_time_s` (total latency still
includes it). Do not reseed performance baselines because that boundary moved.

Check with `bash scripts/validate_wan.sh all` on a GPU. Its goldens do not
establish long-rollout quality, distilled-model quality, or full pipeline parity.
