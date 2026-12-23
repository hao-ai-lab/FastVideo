---
name: add-attention-backend
description: Add or change an attention backend in FastVideo. Use when adding an AttentionBackendEnum name, wrapping a new kernel, editing fastvideo/attention/backends/ or get_attn_backend_cls, letting a model use another backend, or finding out why the backend you asked for is not the one that runs.
---

# Add or change an attention backend

Read `fastvideo/attention/AGENTS.md` first (how a backend is selected). The
interfaces, a class skeleton, and the kernel build steps are in
`docs/contributing/attention_backend.md`. This skill covers the wiring that is
easy to miss and the failures this repository has had.

## Wiring

1. Add the name to `AttentionBackendEnum` in
   `fastvideo/platforms/interface.py`. `get_name()` returns the same string.
2. Add a branch to `get_attn_backend_cls` in `fastvideo/platforms/cuda.py`,
   and in the other platform files you support.
3. Allow it where the layer is built: the DiT config's
   `_supported_attention_backends`, and any tuple on the attention class
   (`WanSelfAttention` intersects the two).
4. If it needs metadata: `DistributedAttention` takes `attn_metadata` as an
   argument, `LocalAttention` reads it from the forward context. The shared loop
   in `fastvideo/pipelines/stages/denoising.py` builds metadata only for
   `VideoSparseAttentionBackend`, so wire yours into each denoising stage that
   runs it.
5. Support both `DistributedAttention` and `LocalAttention`, or say in the
   module docstring which one does not work.

## Proof

- Assert `layer.backend` is your enum value. An unsupported or unavailable
  choice can fall back with only a log line, and a test that compares the
  fallback with SDPA passes.
- Compare with `TORCH_SDPA` on the same inputs: boolean, integer, and additive
  masks, unequal query and key lengths, and a non-default `softmax_scale`.
- Tests go in `fastvideo/tests/attention/`. The unit lane
  (`.buildkite/scripts/unit_test.sh`) collects the whole directory with
  `-m "not gpu"` and `FASTVIDEO_FA4=0`. A test marked `gpu` runs in CI only if
  a script in `.buildkite/scripts/lanes/` names it.

## Gotchas

Each of these broke here. The number is the upstream pull request.

- **Importable is not capable.** The pinned `flash_attn.cute` imports fine and
  has no NVFP4 forward. Probe the kernel's signature, as
  `flash_attn_cute.fp4_forward_available()` does (2067).
- **Kernel builds disagree on keywords.** Pass optional arguments only when the
  installed signature declares them; see `_accepted` in
  `attention/utils/flash_attn_cute.py` (2043).
- **Gate GPU tests on the architectures the kernel is built for.** The
  `fp4attn` extension is built only for sm_120a and sm_121a, so tests behind a
  `>= 10` capability check ran on sm_100 and failed (2112).
- **Masks and scale must match SDPA.** An integer mask means 0/1 validity, and
  `softmax_scale` must reach every path, including the one without padding
  (2080).
- **Buffers cached on metadata or a builder outlive the step.** Writing into one
  in place while tracking gradients keeps the graph alive and can fail in
  backward. Allocate a fresh buffer under grad (1858).
- **Python branches on per-request shapes recompile under regional
  `torch.compile`** until `FailOnRecompileLimitHit`. Warm up on several prompt
  lengths, then check that new lengths add no graphs; see
  `test_regional_compile_reuses_graphs_across_prompt_lengths` in
  `fastvideo/tests/attention/test_vsa_h3_blackwell_route.py` (1942).
