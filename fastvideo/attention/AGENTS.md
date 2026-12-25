# Attention backends

`selector.py` resolves a backend class, `layer.py` wraps it as
`DistributedAttention` or `LocalAttention`, and `get_attn_backend_cls` in
`fastvideo/platforms/` maps enum names to classes. Read the `get_attn_backend`
and `effective_attention_backend` docstrings before changing how a request is
resolved. Guide: `docs/contributing/attention_backend.md`.

## Traps

- **A wrong choice falls back quietly.** A backend that a layer does not list in
  `supported_attention_backends`, or that is not installed, can be replaced with
  only a log line, so a comparison with SDPA still passes. Assert
  `layer.backend` in tests and benchmarks.
- **The request is fixed at load time** and recorded on each component's config.
  Do not switch it at runtime, set `FASTVIDEO_ATTENTION_BACKEND` mid-process, or
  add `cache_clear()`. `_component_attention_backend_scope` is transitional; do
  not build on it.
- **A component that picks its own structure by backend** (LTX-2's VSA path) calls
  `effective_attention_backend(config)`. Reading
  `_resolved_attention_backend` alone lets structure and layers disagree.
  `WanTransformer3DModel` instead resolves once in its constructor and passes that
  value to every attention layer as `requested_backend`, where `None` means
  automatic selection and `NO_REQUEST` means no opinion.
- **Metadata is not automatic.** The shared `pipelines/stages/denoising.py`
  builds it only for VSA and VMoBA, and other denoising stages build their own.
  Wire a backend that needs it into every stage that runs it.
- **Enum values are positional** and
  `fastvideo/tests/attention/test_flashinfer_scope.py` pins them: append new
  names at the end.
- **Importable is not capable.** Gate on what the installed kernel's signature
  accepts (`utils/flash_attn_cute.py`), not on a successful import.
- **FP4 routes differ by architecture.** The `fp4attn` extension in
  `fastvideo-kernel` is built only for sm_120a and sm_121a; sm_100a and sm_103a
  go through the FP4 FA4 fork. Gate a test on the route it needs, not on
  "sm_100 or newer".
- **Masks and scale must match SDPA:** an integer mask means 0/1 validity, and
  `softmax_scale` applies on every path, including the unpadded one.
- **Buffers cached on metadata or a builder outlive the step.** Writing into one
  in place under grad keeps the graph alive and can fail in backward.
- **Python branches on request shapes recompile** under regional
  `torch.compile` until `FailOnRecompileLimitHit`.

## Model code

Call attention through `DistributedAttention` or `LocalAttention`, not raw SDPA.
The exception is an unusual cross-modality flat stream that neither matches;
document its sequence-parallel gap in the model file.
