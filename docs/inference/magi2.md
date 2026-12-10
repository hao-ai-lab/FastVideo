# MAGI-2 Preview Text to Video with Audio

MAGI-2 Preview (SandAI) generates a 10 s video and its stereo soundtrack from one prompt. Its preview DiT is a 114B
mixture-of-experts transformer that denoises video, audio and text tokens in a single sequence: 40 layers, of which
layers 2-37 route every token's 3072 channels through 12 independent heads of 256 experts each (top-6), with
hyper-connected (mHC) residual streams and attention sinks. Prompts are encoded with Qwen3.5-27B, the video is decoded
with the Wan2.2 VAE and the audio with Stable Audio Open's autoencoder.

FastVideo supports the release's 540p text-to-video path, which runs the preview DiT alone, and its 1080p path, which
adds a 6.7B refiner DiT and the Turbo VAE decoder. Image-to-video is not supported yet.

## Model

| Source | Pipeline | Workloads | Example |
|---|---|---|---|
| `sand-ai/MAGI-2-preview` (converted) | `Magi2Pipeline` | T2V (with audio) | [`basic_magi2.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_magi2.py) (540p), [`basic_magi2_1080p.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_magi2_1080p.py) (1080p) |

The release is not in Diffusers layout. Convert it once; the large tensors are hard-linked (or symlinked across
filesystems), not copied:

```bash
python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \
    --src /path/to/MAGI-2-preview --dst /path/to/MAGI-2-preview-FastVideo
```

If the snapshot has `refiner/` and `turbo_vae/`, the converter also writes `transformer_2/` (the refiner shards, linked)
and `turbo_vae/` (the decoder's EMA weights, extracted from the training checkpoint). The converter downloads the
Diffusers Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `vae/` only) and, if the release
snapshot has no text-encoder weights, `Qwen/Qwen3.5-27B` (its `text_encoder/` is byte-identical to that repo). A
directory whose name contains `magi-2`, or whose `model_index.json` declares `Magi2Pipeline`, resolves to this
pipeline. The defaults come from the `magi2_preview_540p` preset:

| Setting | Default |
|---|---|
| Resolution | 512x896 (multiples of 16) |
| Length | 10 s, 125 frames at 12.5 fps. 10 s is the only duration the model supports |
| Audio | Stereo, 44.1 kHz, generated jointly with the video |
| Steps | 100, flow UniPC (order 2, bh2) with shift 7 |
| Guidance | Video 5.0 (`guidance_scale`), audio 7.0 (`audio_guidance_scale` on the pipeline config) |
| Negative prompt | The release's default, covering picture, sound and speech defects; used when the request's negative prompt is empty |

MAGI-2 is trained on long structured captions (`global_layer`, `dynamic_layer`, ...). A JSON prompt is rendered to the
same compact text the release feeds its text encoder; `basic_magi2.py` runs the release's own text-to-video example.
The release README ships system prompts for an LLM that writes such captions from a plain description.

## 1080p

`refine_enabled=True` loads the refiner and the Turbo VAE and runs the release's `1080p` preset (`magi2_refiner_1080p`)
after the 540p preview, which is unchanged:

| Setting | Default |
|---|---|
| Upsampling | The preview latent (32 x 32 x 56) is interpolated trilinearly to twice the frame rate and the target grid (63 x 68 x 120 for 1920x1088), then re-noised to step 220 of a zero-terminal-SNR DDPM schedule |
| Refiner | 5 flow-UniPC steps with shift 5, video CFG 2.0 (cond and uncond as two passes); video and text tokens only |
| Window attention | Video tokens in 8x4x4-latent blocks attend to blocks within 2 blocks in t, h and w, plus the text; text attends to everything |
| Output | 249 frames at 1920x1088, 25 fps, decoded with the Turbo VAE (bf16, sliding window); the audio is the preview's |

`refine_num_inference_steps` and `refine_guidance_scale` on `VideoGenerator.from_pretrained` override the step count
and the CFG scale; the refiner size, shift and noise level are `Magi2T2VConfig.refiner_*` fields. The refiner draws its
noise from the request's generator after the preview's, so a seed reproduces the whole clip. The release's MagiAttention
call is a FlexAttention block mask in FastVideo, computed from the block grid without materializing the mask. The
attention length is padded to a multiple of 2048, so the conditional and unconditional passes (whose prompts differ in
length) share one compiled kernel.

As in the release, only one DiT is on the GPU at a time (`Magi2T2VConfig.refiner_offload_preview`, on by default).
The refiner waits in pinned host memory while the preview samples. The preview's weights move there for the refiner and
stay there through the video and audio decode; they return to the GPU at the start of the next request's denoising.
The first 1080p request also allocates the preview's pinned host buffers during its swap; later requests reuse them
(see [Hardware](#hardware)).

`Magi2T2VConfig.video_decoder` picks the video decoder: `"auto"` (the default) uses the Turbo VAE after the refiner and
the Wan2.2 VAE otherwise, `"turbo"` and `"wan"` force one. The release decodes its 540p output with the Turbo VAE as
well; `video_decoder="turbo"` reproduces that.

## Usage

```bash
MAGI2_MODEL_PATH=/path/to/MAGI-2-preview-FastVideo MAGI2_NUM_GPUS=2 \
    python examples/inference/basic/basic_magi2.py
```

```python
from fastvideo import VideoGenerator

generator = VideoGenerator.from_pretrained(
    "/path/to/MAGI-2-preview-FastVideo",
    num_gpus=2,
    text_encoder_cpu_offload=True,
)
generator.generate({
    "prompt": "A red fox crossing fresh snow at sunrise, wind in the pines.",
    "output": {"output_path": "outputs", "output_video_name": "fox"},
})
```

## Hardware

The preview DiT is 228 GB in bf16, almost all of it routed experts. Sequence parallelism also shards the experts: with
`num_gpus=N` each GPU keeps 217 GB / N of routed experts plus a replicated copy of the remaining 11 GB, so `N` must
divide 12. The 27B text encoder stays on the CPU and visits the GPU only to encode the prompts. The checkpoint is
staged in host memory while each GPU keeps its slice, so loading needs about 150 GB of RAM.

Measured for the default 540p, 10 s, 100-step request (video and audio, CFG for both in one pass):

| Per GPU | 2x B200 (180 GB) | 4x H100 (94 GB) |
|---|---|---|
| DiT weights | 119 GB | 65 GB |
| Peak allocated by PyTorch | 139.7 GiB | 75.3 GiB |
| Peak in use on the device (`nvidia-smi`) | 148.7 GiB | 89.0 GiB |
| Denoising | 10.2 s per step, 17 min for 100 steps | 5.0-5.2 s per step, 8.3-8.6 min for 100 steps |
| Loading | 3.4 min | 6.5-30 min (shared network filesystem, depending on what it has cached) |

GPUs with 80 GB have not been tested. At 4 GPUs the peak allocation alone leaves them almost no headroom; 6 GPUs
(47 GB of weights each) is the next size that divides 12.

Measured for the 1080p request (the same 540p preview, then 5 refiner steps with CFG and the Turbo VAE decode), the
first request after loading:

| Per GPU | 2x B200 (180 GB) | 4x H100 (94 GB) |
|---|---|---|
| Weights on the GPU | The preview's 119 GB while it samples, the refiner's 13 GB (replicated) while it samples | The preview's 65 GB, then the refiner's 13 GB |
| Peak allocated by PyTorch | 139.7 GiB in the preview, 117.1 GiB in the refiner, 149.6 GiB in the Turbo VAE decode | 75.3 GiB (first request), 78.0 GiB (second) |
| Peak in use on the device (`nvidia-smi`) | 149.4 GiB through the refiner, 175.0 GiB while decoding and saving the video | 91.6 GiB |
| Preview | 10.2 s per step, 17 min for 100 steps | 5.1 s per step, 8.6 min for 100 steps |
| Weight swap | 55 s to move the preview to host and the refiner to the GPU, 2.5 s back | 115 s the first time (the host copies are allocated), 1.7 s later; 1.6 s back at the next request |
| Refiner | 21.8 s per step (two passes), 120 s for 5 steps including the first step's compilation | 19-21 s per step, 99 s for 5 steps on the second request |
| Turbo VAE decode | 10.2 s for 249 frames at 1920x1088 | 13 s with cuDNN 9.20 or newer, about 9.5 min with cuDNN 9.10 (see below) |
| Whole request | 20.5 min | 12.9 min (first), 10.7 min (second) with cuDNN 9.20; 24.1 and 20.9 min with cuDNN 9.10; all with the parity harness's dumps |
| Loading | 5.2 min | 8-26 min (shared network filesystem, depending on what it has cached) |

These B200 numbers were measured when the preview's weights still returned to the GPU right after the refiner, so the
decode peaks above include them (111 GiB); they now stay in host memory until the next request. On 4x H100 94 GB that
difference decides whether 1080p fits: with the preview back on the GPU the Turbo VAE decode ran out of memory (77.7
GiB allocated, 7.2 GiB more requested), with the preview in host memory the GPUs stayed at or below 69 GB through the
decode. The decode stage also converts the frames to uint8 and copies them to host memory itself: when the main
process did that from the worker's GPU tensor, its own allocator kept about 7.4 GiB of GPU 0 after a 1080p request,
and the next request's preview denoising ran out of memory on H100. With both changes two 1080p requests in a row
fit on 4x H100 94 GB, as the table shows.

The Turbo VAE decode needs cuDNN 9.20 or newer on Hopper. torch's CUDA 12.6 wheels pin cuDNN 9.10.2, which has no fast
kernels for the decoder's 3D convolutions on H100: the same 1080p decode took 630 s with it and 13 s with cuDNN 9.20,
9.24 or 9.29 in the same environment, at the same peak memory (32 GiB allocated); cuDNN autotuning
(`torch.backends.cudnn.benchmark`) does not help. torch's CUDA 13 wheels pin cuDNN 9.20. In a CUDA 12 environment,
install `nvidia-cudnn-cu12>=9.20` over torch's pin (the H100 measurements loaded each version with `LD_PRELOAD`). The
decode stage logs a warning when it finds an older cuDNN on a Hopper GPU. The 540p request decodes with the Wan2.2 VAE
and takes the same time with either cuDNN (6 s for the decode).

1080p also needs host memory for the swaps: pinned copies of each GPU's share of the preview and of the refiner. On 4x
H100, together with the text encoder on the CPU, that came to about 610 GB of shared host memory.

On Blackwell the routed experts run through PyTorch grouped GEMMs; on Hopper they use the release's Triton kernel
(vendored in `fastvideo/models/dits/magi2/mh_moe_triton.py`). Attention calls PyTorch's fused SDPA kernels directly,
because the sink correction needs the softmax log-sum-exp. FlashAttention-3, MagiAttention and MagiCompiler are not
required.

## Parity

`tests/local_tests/magi2/` checks the port against the official code (SandAI-org/MAGI-2-preview at `073c84f2`):

- The preview DiT matches the official model bit for bit on a reduced configuration, and real-weight layers (a dense
  multi-modality layer and an MoE layer) match bit for bit, with deterministic MoE scatter and the same attention
  kernel on both sides.
- Token packing, prompt normalization, the Qwen3.5-27B prompt embeddings and the converted Stable Audio decoder match
  exactly.
- Two-GPU sequence/expert parallelism matches the single-GPU forward within bf16 tolerance.
- The refiner matches the official one bit for bit on a reduced configuration and on real-weight layers 0-2, with
  FlexAttention on both sides (the official side on the mask spelled out from its own `(q_range, k_range)` pairs).
  Its packing, window mask (including the full 1080p layout), noise schedule and re-noised starting latent match
  exactly. Against the release's own non-Hopper attention (FlashAttention 2 per range with log-sum-exp merging) the
  port differs as much as the official model does when it uses FlexAttention instead (relative L2 0.0063 for both).
- The converted Turbo VAE decodes bit for bit like the official decoder with the release weights.
- End to end on 4x H100 against SandAI's own pipeline, with its starting noise and prompt embeddings fed to FastVideo:
  after 2 and after 100 steps the final latents differ from SandAI's no more than two FastVideo runs differ from each
  other (bf16 MoE accumulation is not deterministic). The decoded videos show the same shot and camera move, and the
  speech falls at the same time.

See `tests/local_tests/magi2/README.md` for how to run them.

## License

The MAGI-2 code and weights are Apache-2.0. The bundled Stable Audio Open 1.0 autoencoder is distributed under the
Stability AI Community License.
