# MAGI-2 Preview Text/Image to Video with Audio

MAGI-2 Preview (SandAI) generates a 10 s video and its stereo soundtrack from one prompt. Its preview DiT is a 114B
mixture-of-experts transformer that denoises video, audio and text tokens in a single sequence: 40 layers, of which
layers 2-37 route every token's 3072 channels through 12 independent heads of 256 experts each (top-6), with
hyper-connected (mHC) residual streams and attention sinks. Prompts are encoded with Qwen3.5-27B, the video is decoded
with the Wan2.2 VAE and the audio with Stable Audio Open's autoencoder.

FastVideo supports the release's 540p text-to-video and image-to-video paths, which run the preview DiT alone. The
1080p refiner and the Turbo VAE decoder are not supported yet.

## Model

| Source | Pipeline | Workloads | Example |
|---|---|---|---|
| `sand-ai/MAGI-2-preview` (converted) | `Magi2Pipeline` | T2V, I2V (with audio) | [`basic_magi2.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_magi2.py), [`basic_magi2_i2v.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_magi2_i2v.py) |

The release is not in Diffusers layout. Convert it once; the large tensors are hard-linked (or symlinked across
filesystems), not copied:

```bash
python scripts/checkpoint_conversion/convert_magi2_to_fastvideo.py \
    --src /path/to/MAGI-2-preview --dst /path/to/MAGI-2-preview-FastVideo
```

The converter downloads the Diffusers Wan2.2 VAE (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `vae/` only) and, if the release
snapshot has no text-encoder weights, `Qwen/Qwen3.5-27B` (its `text_encoder/` is byte-identical to that repo). A
directory whose name contains `magi-2`, or whose `model_index.json` declares `Magi2Pipeline`, resolves to this
pipeline. The defaults come from the `magi2_preview_540p` preset (`magi2_preview_540p_i2v` has the same values):

| Setting | Default |
|---|---|
| Resolution | 512x896 (multiples of 16) |
| Length | 10 s, 125 frames at 12.5 fps. 10 s is the only duration the model supports; other `num_frames` or `fps` values are rejected. The OpenAI server uses 12.5 fps when a request omits `fps` |
| Audio | Stereo, 44.1 kHz, generated jointly with the video |
| Steps | 100, flow UniPC (order 2, bh2) with shift 7 |
| Guidance | Video 5.0 (`guidance_scale`), audio 7.0 (`audio_guidance_scale` on the pipeline config). A scale of 1 or less turns guidance off for that modality only |
| Videos per request | 1; a larger `num_videos_per_prompt` is rejected |
| Trajectory output | Not recorded; `return_trajectory_latents` and `return_trajectory_decoded` are rejected |
| Negative prompt | The release's default, covering picture, sound and speech defects; used when the request's negative prompt is empty |

MAGI-2 is trained on long structured captions (`global_layer`, `dynamic_layer`, ...). A JSON prompt is rendered to the
same compact text the release feeds its text encoder; `basic_magi2.py` runs the release's own text-to-video example.
The release README ships system prompts for an LLM that writes such captions from a plain description.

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

## Image to Video

Pass an image with the request. Nothing else changes: same preset values, negative prompt and guidance.

```python
generator.generate({
    "prompt": open("assets/prompts/magi2_preview_i2v.txt").read(),
    "inputs": {"image_path": "/path/to/first_frame.jpeg"},
    "output": {"output_path": "outputs", "output_video_name": "girl_to_ocean"},
})
```

MAGI-2 does not overwrite the first video latent with the image, as Wan TI2V does. It conditions the whole clip on the
image through extra clean tokens, following the release:

- The image is scaled so its long edge matches the video's (896 at 540p), letterboxed on white rather than cropped,
  floored to a multiple of 32 and encoded with the Wan2.2 VAE into a single latent frame (30x56 tokens for a 16:9
  image).
- The prompt gains `The first frame refers to <Figure 1>` (a `reference_layer` entry for JSON prompts). The image's
  special token is the prompt embedding averaged over the tokens of `<Figure 1>`.
- Each CFG half appends `[special token | image tokens]` after the text. The special token routes as text and the
  image tokens as video. They sit after the clip on the RoPE time axis, with diffusion time 0. The unconditional half
  keeps the image (the release's `use_ref_for_uncond`), so guidance steers the text alone. Set
  `ref_image_for_uncond=False` on the pipeline config to zero it instead.
- The audio is generated as in text-to-video; the image adds no audio input.

Write the prompt as if the clip starts from the image: the release's examples begin with "Starting from the exact
framing of the input image". `ref_image_type="square"` on the pipeline config encodes the image at 320x320 instead.
Only one image per request is supported; the release can also take several images tagged `<Figure N>`.

## Hardware

The preview DiT is 228 GB in bf16, almost all of it routed experts. Sequence parallelism also shards the experts: with
`num_gpus=N` each GPU keeps 217 GB / N of routed experts plus a replicated copy of the remaining 11 GB, so `N` must
divide 12. `use_fsdp_inference=True` is rejected with more than one GPU. The 27B text encoder stays on the CPU and visits the GPU only to encode the prompts. The checkpoint is
staged in host memory while each GPU keeps its slice, so loading needs about 150 GB of RAM.

Measured for the default 540p, 10 s, 100-step request (video and audio, CFG for both in one pass):

| Per GPU | 2x B200 (180 GB) | 4x H100 (94 GB) |
|---|---|---|
| DiT weights | 119 GB | 65 GB |
| Peak allocated by PyTorch | 139.7 GiB | 75.3 GiB |
| Peak in use on the device (`nvidia-smi`) | 148.7 GiB | 89.0 GiB |
| Denoising | 10.2 s per step, 17 min for 100 steps | 5.0-5.2 s per step, 8.3-8.6 min for 100 steps |
| Loading | 3.4 min | 6.5-30 min (shared network filesystem, depending on what it has cached) |

Image-to-video adds 1,681 tokens per CFG half for a 16:9 image (about 3% of the sequence). On 2x B200 the release's
`sample_000` example ran at 10.8 s per step (18 min for 100 steps). Peak allocation was 140.9 GiB per GPU in PyTorch
and 151.4 GiB in `nvidia-smi`, and loading took 5.3 min. On 4x H100 the same example ran at 5.23 s per step (8.7 min
for 100 steps), with 77.5 GiB allocated by PyTorch and 90.8 GiB of the card's 93.1 GiB in use in `nvidia-smi`, so 94 GB
GPUs have little headroom left for image-to-video.

GPUs with 80 GB have not been tested. At 4 GPUs the peak allocation alone leaves them almost no headroom; 6 GPUs
(47 GB of weights each) is the next size that divides 12.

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
- Image-to-video: image preprocessing, the `<Figure 1>` prompt hint and special token, the Wan2.2 VAE image latent
  (the converted Diffusers VAE against the release's `Wan2.2_VAE.pth`, both uncompiled) and the packed CFG step with
  the image block match exactly. The reduced DiT forward with the image block is bit-identical.
- Two-GPU sequence/expert parallelism matches the single-GPU forward within bf16 tolerance.
- End to end on 4x H100 against SandAI's own pipeline, with its starting noise and prompt embeddings fed to FastVideo:
  after 2 and after 100 steps the final latents differ from SandAI's no more than two FastVideo runs differ from each
  other (bf16 MoE accumulation is not deterministic). The decoded videos show the same shot and camera move, and the
  speech falls at the same time.
- Image-to-video end to end on 4x H100, the same way, with SandAI's image latent and image special token also fed to
  FastVideo (the release's `sample_000`, 100 steps). The final latents differ from SandAI's by 0.263 (video) and
  0.082 (audio) relative L2; two FastVideo runs differ by 0.250 and 0.181. The decoded frames match shot for shot, and
  the first frame is equally close to the input image on both sides (SSIM 0.79).
- Computed by FastVideo itself, the image latent is within 2.2e-4 (relative L2) of SandAI's. The prompt embeddings
  differ by 6.4e-2 (1.2e-2 for the image special token, which is pooled from them). That gap comes from the software
  environment: SandAI's own encoder code reproduces FastVideo's embeddings exactly in FastVideo's environment, and
  SandAI's exactly in SandAI's container.

See `tests/local_tests/magi2/README.md` for how to run them.

## License

The MAGI-2 code and weights are Apache-2.0. The bundled Stable Audio Open 1.0 autoencoder is distributed under the
Stability AI Community License.
