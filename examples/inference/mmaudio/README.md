# MMAudio Dataset Inference

This example exports a trained MMAudio PostHocEMA checkpoint and runs
multi-GPU dataset generation with FastVideo's native `MMAudioPipeline`,
producing WAV files and an `eval_manifest.jsonl` manifest.

> **Evaluation:** Native audio metrics (`audio.frechet_distance`,
> `audio.kl_divergence`, `audio.clap_score`, `audio.desync`) and the isolated
> `av-benchmark` evaluation wrapper live in the standalone
> [`fastvideo-eval`](https://github.com/fastvideo-project/fastvideo-eval)
> repository under `examples/mmaudio/`.

## 1. Export the Final EMA

Export the transformer checkpoint together with the frozen audio VAE, vocoder,
scheduler, and conditioning encoders:

```bash
bash examples/inference/mmaudio/export_final_ema.sh
```

Override `EMA_CHECKPOINT`, `OUTPUT_MODEL`, or `ASSET_ROOT` as needed.

## 2. Multi-GPU Inference

Generate WAV outputs and `eval_manifest.jsonl` across multiple GPUs:

```bash
FEATURE_ROOT=/path/to/datasets/VGGSound/mmaudio_features_torio/test \
bash examples/inference/mmaudio/run_inference_vggsound.sh
```

For a four-sample smoke test:

```bash
MAX_SAMPLES=4 \
FEATURE_ROOT=/path/to/datasets/VGGSound/mmaudio_features_torio/test \
OUTPUT_DIR=outputs/mmaudio_small_44k_ema_300000_vggsound_smoke \
bash examples/inference/mmaudio/run_inference_vggsound.sh
```

Existing WAV files are resumed automatically. Pass `--overwrite` to
`eval_mmaudio_dataset.py` when intentional regeneration is required.
