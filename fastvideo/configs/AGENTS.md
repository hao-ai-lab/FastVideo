# `fastvideo/configs/` — Config-Driven Model Registry

Two layers of dataclass configs feed every pipeline: **arch configs** (what the model is) and **pipeline configs** (how to run it).

Wan's transformer config is co-located in `fastvideo/models/wan/config.py`, and
its VAE config in `fastvideo/models/wan/vae_config.py`. `models/dits/wanvideo.py`
and `models/vaes/wanvae.py` under this directory are compatibility re-exports;
pipeline configs now live in `fastvideo/models/wan/pipeline_config.py`, with
`pipelines/wan.py` retaining compatibility exports. Wan variant registration
comes from `fastvideo/models/wan/definition.py`; other model families retain
the layout below.

## How Configs Hook Into the Registry

`fastvideo/registry.py` maps model paths and detectors to config classes. Adding
a new pipeline config requires:

1. Subclass `PipelineConfig` in `pipelines/<model>.py`.
2. Reference its component arch configs (DiT / VAE / encoder / upsampler).
3. Add a `register_configs(...)` block in `fastvideo/registry.py`.

Configs that do not appear in `registry.py` are unreachable from `VideoGenerator`.

## Arch vs Pipeline — Where Does This Field Go?

| Field type | Lives on |
|-----------|----------|
| Architecture constants (hidden dim, num heads, layer count) | `configs/models/<role>/<model>.py` |
| Default sampling values (steps, cfg, size, fps) | `pipelines/basic/<model>/presets.py`, registered in `registry.py:_register_presets` |
| Pipeline wiring defaults (flow shift, component precision) | `configs/pipelines/<model>.py` |
| Runtime overrides (precision, sp_size, tp_size, attention backend) | `configs/pipelines/base.py` defaults + CLI flags via `fastvideo_args.py` |
| `param_names_mapping` for HF → FastVideo state-dict | Arch config (lives with the model definition) |

If a knob is tunable per inference call → `SamplingParam`, not `PipelineConfig`.

## Anti-Patterns

- Hard-coding architecture constants inside model classes — always read from the arch config.
- Using `argparse` directly here. Configs deserialize from dicts via `update_config_from_args`.
- Importing from `fastvideo.pipelines` here. Configs are the lower layer; the dependency is one-way.
