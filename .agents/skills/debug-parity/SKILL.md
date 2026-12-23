---
name: debug-parity
description: Find where a FastVideo model, VAE, encoder, or pipeline diverges from its official or Diffusers reference. Use when a parity or golden test fails or only skips, a ported model produces noise or visibly wrong output, or a refactor or kernel change moves numbers that should not move.
---

# Debug a parity mismatch

## Order of work

1. **Check that the test ran.** Tests in `tests/local_tests/` skip when weights,
   the reference clone, or a GPU are missing, and CI never runs them. Read the
   passed and skipped counts.
2. **Shrink the boundary.** Compare in this order and stop at the first
   failure: loaded weights (missing and unexpected `state_dict` keys), one
   module's forward, the whole transformer, pipeline latents, decoded output.
   Use the same inputs, seed, and dtype on both sides, and set
   `FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA` while locating the difference.
3. **Find the first divergent layer** with activation tracing
   (`docs/contributing/activation_trace.md`). The environment variables alone
   attach hooks only to a pipeline's `transformer`. In a standalone script, set
   them and also call `attach_activation_trace(model)` from
   `fastvideo/hooks/activation_trace.py`, then `detach_activation_trace` on the
   result.
4. For a component that already has a golden gate
   (`fastvideo/tests/golden_gate/`), run it; for Wan,
   `bash scripts/validate_wan.sh all`. See `docs/contributing/testing.md`.
5. Report which tests passed and which skipped, the GPU, dtype, backend, and
   the maximum difference.

## Gotchas

- **Comparing FastVideo with itself hides layout bugs.** MagiHuman passed
  pipeline parity with the wrong video patch order, because both sides used the
  same packer, and produced noise. Compare with the official packer and look at
  decoded output:
  `.agents/lessons/2026-05-07_silent-channel-major-packing-bugs.md`.
- **Where the reference casts matters.** Error that grows with depth pointed to
  dtype boundaries around attention and the residual stream, and to a test that
  applied the scheduler shift twice:
  `.agents/lessons/2026-05-07_dit-dtype-boundary-with-flash-attn.md`.
- **A converter can silently round weights.** One variant failed while another
  passed because `--cast-bf16` touched tensors that must stay fp32:
  `.agents/lessons/2026-05-07_conversion-cast-bf16-suffix-allowlist.md`.
- **A test can take another route than the one it names.** Clearing one kernel
  flag may still leave a different compiled kernel selected. Assert the backend
  or route that ran.
- **Component parity is not request determinism.** Comparing every GEMM output
  synchronized execution and hid a difference between requests. Repeat complete
  requests without extra checks:
  `.agents/lessons/2026-10-23_asynchronous-gemm-parity.md`.
- **Do not overwrite a golden reference with the new output to clear a
  failure.** A missing reference or a mismatched environment is not a pass.
