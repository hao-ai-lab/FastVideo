# Kandinsky S2V Local Tests

Local-only parity tests for the `kandinsky_s2v` FastVideo port (speech-to-video: a reference frame plus a speech
track to an avatar video; pi-Flow distilled checkpoints). Compares the FastVideo port against the Diffusers
reference (`diffusers.KandinskyS2VTransformer3DModel` and the `KandinskyS2VDistilledModularPipeline` blocks);
skipped in CI.

## Reference Assets

| Field | Value |
|---|---|
| Model family | `kandinsky_s2v` |
| Workload types | `I2V` (reference frame + speech track) |
| Official reference | `diffusers.KandinskyS2VTransformer3DModel`, `diffusers.modular_pipelines.kandinsky_s2v` (huggingface/diffusers#15164, released in `diffusers` 0.43.0) |
| Local reference dir | set `KANDINSKY_S2V_DIFFUSERS_REPO_PATH` to a `diffusers` checkout that provides Kandinsky S2V; only needed when the installed `diffusers` is older than 0.43.0. The transformer test prepends its `src/` to `sys.path`; the pipeline test runs the reference in a subprocess (`diffusers_reference.py`), since a second Diffusers must not share a process with the one FastVideo's own classes were built from |
| HF weights | `kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers`, `kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers` |
| HF revision | `main` |
| Local weights dir | `official_weights/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers` (env: `KANDINSKY_S2V_DIFFUSERS_PATH`, `KANDINSKY_S2V_TRANSFORMER_PATH`). The pipeline test builds the pipeline through the registry, so the directory name must carry `kandinsky-s2v` and `distill` (a Hub-cache snapshot is named by its hash: link it under such a name) |
| Source layout | `diffusers` (modular: `modular_model_index.json`) |
| Needs conversion | no: the parameter names are the training ones, and the port keeps them (empty `param_names_mapping`) |

## Weight Setup

```bash
hf download "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers" \
    --local-dir "official_weights/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers"
# Only with diffusers < 0.43.0 installed:
export KANDINSKY_S2V_DIFFUSERS_REPO_PATH=/path/to/diffusers-checkout-with-kandinsky-s2v
```

## Tests in this directory

```bash
pytest tests/local_tests/kandinsky_s2v/ -v -s
```

| Component | Test | Concerns |
|---|---|---|
| `transformer` (KandinskyS2VTransformer3DModel) | [`test_kandinsky_s2v_transformer_parity.py`](./test_kandinsky_s2v_transformer_parity.py) | Same parameters and dtypes (fp32 time embedding, modulation and norms); one forward with all three FramePack memory scales; needs a CUDA GPU |
| pipeline (KandinskyS2VDistilledPipeline) | [`test_kandinsky_s2v_pipeline_parity.py`](./test_kandinsky_s2v_pipeline_parity.py) | Synthetic frame and 6 s track (two chunks); every link compared with zero tolerance: prompt, pooled and speech embeddings, reference latent, each chunk's latents, decoded video; needs a CUDA GPU with the Lite-distill pipeline twice in turn (~5 min on an H100) |

The SSIM regression test is `fastvideo/tests/ssim/test_kandinsky_s2v_similarity.py` (Lite-distill, public frame and
speech track, two chunks).

## Pipeline parity (end to end)

Every link and the decoded video are bit-identical to the Diffusers modular pipeline in the same environment (H100:
the test above on Lite-distill, 2026-12-03; a 12 s, three-chunk clip at 512x768 on Lite-distill and Pro-distill,
2026-11-04). Two things must be matched or the comparison reports a 28-40 dB "mismatch" that is not one (the test
matches both):

1. **The cuDNN SDPA backend.** Importing `fastvideo` calls `torch.backends.cuda.enable_cudnn_sdp(False)`
   (`fastvideo/platforms/cuda.py`); a Diffusers process keeps it on and picks other attention kernels in the Omni
   encoder, the DiT and the VAE. Disable it in the reference process.
2. **The prompt.** `VideoGenerator.generate_video` strips the prompt; the Diffusers `DEFAULT_PROMPT` ends with a space,
   which is one more token. Pass the stripped prompt to the reference.

Judge per chunk: the FramePack memory carries any deviation into the next chunk, so an average over the clip hides
where it starts.

## Sequence parallelism

`fastvideo/tests/distributed/test_sp_kandinsky_s2v.py` (CI-style, random tiny model, needs 2 or 4 GPUs) holds the
sharded forward to the single-rank one, with a split that falls mid-frame and a tail-padded one. On the real
checkpoints (2026-12-03, H100, with the Thinker on rank 0 only and the chunks decoded in parallel) the whole pipeline
is bit-identical to one GPU: Lite-distill on 2/4 GPUs, Pro-distill on 2/4/8 GPUs. Compare runs made on the same kind of
CPU: the speech features (Whisper feature extractor, numpy) differ in their last bits between Intel and AMD hosts.
