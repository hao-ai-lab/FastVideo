# `fastvideo/pipelines/` — Pipeline Composition

Diffusion pipelines are **compositions of `PipelineStage` objects**. Each stage owns one verb (validate / encode / schedule / denoise / decode). Adding a model means assembling stages, not subclassing a megapipeline.

## Stage Authoring Rules

- Subclass `PipelineStage` from `stages/base.py`. Implement `forward(batch, args) -> ForwardBatch`.
- Put shape and type checks in `verify_input` / `verify_output` (both return `VerificationResult`; the defaults check nothing). Failures raise `StageVerificationError`.
- Mutate `ForwardBatch` only by reassigning fields you declared in `pipeline_batch_info.py`. New keys → add to the dataclass first.
- Stages must be **deterministic given the same `ForwardBatch + FastVideoArgs`**. Side effects (logging, profiling) only.
- Read all knobs from the passed-in `FastVideoArgs` / `PipelineConfig`. Never `os.getenv` directly.

## Per-Model Pipeline Pattern (`basic/<model>/`)

`<model>_pipeline.py` composes the stage list and `presets.py` holds the
sampling presets. Two registrations are easy to miss:

- `pipeline_registry.py` finds a pipeline class only through a module-level
  `EntryClass` (a class or a list).
- `fastvideo/registry.py:_register_presets` must import the `presets.py`
  constants, or the preset does not exist.

## Forking vs Reusing a Stage

Reuse `stages/text_encoding.py` if your model takes text → embeddings via a standard encoder. Fork only when:

- The model needs a **different ForwardBatch shape** (extra inputs, different output keys).
- The denoising loop has structural differences (causal, refine-then-denoise, multi-stream).

When forking, keep the file name model-prefixed (`gen3c_*`, `matrixgame2_*`) so the registry stays grep-able.

Wan's family-specific stages live in `basic/wan/stages/`; see
`basic/wan/AGENTS.md`. Shared dense scheduling/CFG stays in `stages/denoising.py`.
Do not put Wan expert selection, first-frame VAE execution, or DMD/causal
sampling recipes back into that shared loop. Legacy sampler imports remain
lazy aliases to avoid family/shared import cycles.

## Per-Package `AGENTS.md` (optional)

Add `basic/<model>/AGENTS.md` only for parity invariants the code does not show,
lazy-loaded shared components, or "if you change X, re-run Y" links.
`basic/magi_human/` is an example.

## Anti-Patterns

- Putting a full pipeline in a single file under `basic/<model>/` instead of composing stages.
- Reading config from globals or env vars inside a stage.
- Adding cross-stage state via module-level dicts. Use `ForwardBatch`.
