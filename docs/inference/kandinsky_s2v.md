# Kandinsky S2V 1.0 Speech to Video

`KandinskyS2VDistilledPipeline` generates an avatar video from a reference frame plus a speech track. The whole figure is
animated, not only the head. The speech is a condition, not an output: the model generates no audio, and the saved mp4
carries the track you pass in.

Both conditions go through [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B): its Thinker hidden states
encode the prompt and its audio tower encodes the speech. The speech enters the transformer through cross-attention
adapters aligned frame by frame, so each latent frame attends only to the speech it covers. A clip is generated in
chunks of 5 s (125 frames at 25 fps), each carrying FramePack memory of the previous ones, so longer tracks stay
consistent across chunk boundaries.

## Models

The two pi-Flow distilled checkpoints are supported. Both are official Diffusers repos with a modular manifest
(`modular_model_index.json`), loaded directly.

| Size | Hub repo | Scheduler | Steps | Guidance | Example |
|---|---|---|---|---|---|
| Lite (2B DiT) | `kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers` | `PiflowScheduler` (`n_grid` 5, shift 10.0) | 16 | 1.0 | [`basic_kandinsky_s2v.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_kandinsky_s2v.py) |
| Pro (21B DiT) | `kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers` | `PiflowScheduler` (`n_grid` 5, shift 10.0) | 16 | 1.0 | [`basic_kandinsky_s2v.py`](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_kandinsky_s2v.py) |

Classifier-free guidance is distilled into the student: `guidance_scale` must be 1.0, and there is no negative prompt.
The base (non-distilled) checkpoints are not ported.

## Usage

```bash
python examples/inference/basic/basic_kandinsky_s2v.py
IMAGE_PATH=reference.png AUDIO_PATH=speech.wav python examples/inference/basic/basic_kandinsky_s2v.py
KANDINSKY_S2V_MODEL_PATH=kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers \
  python examples/inference/basic/basic_kandinsky_s2v.py
```

```python
from fastvideo import VideoGenerator
from fastvideo.pipelines.basic.kandinsky_s2v.stages import DEFAULT_PROMPT

generator = VideoGenerator.from_pretrained(
    "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers",
    num_gpus=1,
    dit_cpu_offload=False,
    text_encoder_cpu_offload=True,
)
generator.generate_video(
    DEFAULT_PROMPT,  # the reference prompt; describe the scene to change it
    image_path="reference.png",
    audio_path="speech.wav",  # a path or URL; any sample rate, mono or stereo
    output_path="video_samples_kandinsky_s2v",
)
```

Decoding the speech needs `librosa` (`uv pip install librosa`).

- **Size.** The output size follows the reference frame: the bucket closest in aspect ratio among 512x512, 768x512
  and 512x768 (height x width); `height` and `width` in the request are ignored, as in the native pipeline. The frame
  is resized to cover the bucket and center-cropped.
- **Length.** The number of chunks follows the track, and the video is trimmed to its length.
- **HD.** `KandinskyS2VDistilledHDConfig` switches to the HD grid (1024x1024, 1280x768, 1408x640, 1152x896 and their
  transposes) with a spatially tiled VAE decode; it is meant for Pro-distill, which the native code runs at these sizes
  with the 512-trained weights.

Pro uses the 512 grid by default. To generate HD video with the same weights, pass the HD config when creating the
generator, then call `generate_video` as above.

```python
from fastvideo import VideoGenerator
from fastvideo.configs.pipelines import KandinskyS2VDistilledHDConfig

generator = VideoGenerator.from_pretrained(
    "kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers",
    pipeline_config=KandinskyS2VDistilledHDConfig(),
    text_encoder_cpu_offload=True,
)
```

A local copy of a repo works the same way when its directory name contains both `kandinsky-s2v` (or `kandinsky_s2v`)
and `distill`.

## Multiple GPUs

Pass `num_gpus=N, sp_size=N` to `VideoGenerator.from_pretrained` to run the transformer sequence-parallel: the packed
`[memory | ref | visual]` sequence of each chunk is split evenly across the GPUs (tail-padded when it does not divide),
the visual self-attention runs as Ulysses attention, and the frame-aligned speech cross-attention handles a GPU's slice
starting or ending mid-frame. Around the transformer:

- only GPU 0 loads the 7B Qwen2.5-Omni Thinker and encodes the prompt and the speech, then broadcasts the embeddings
  (CLIP is small and loads everywhere);
- the chunks are decoded in parallel, chunk `k` on GPU `k mod N`, and gathered: a three-chunk clip decodes in the time
  of one on three or more GPUs.

The attention heads must divide over the GPUs: Lite has 28 heads (2 or 4 GPUs, not 8), Pro 32 (2, 4 or 8). The whole
pipeline is bit-identical to one GPU on every count measured below, on the same machine. Across machines it is not:
the speech features (the Omni processor's Whisper feature extractor, in numpy) differ in their last bits between CPU
types, which grows to 30-45 dB by the third chunk, so compare runs made on the same kind of CPU.

H100 80 GB, 11.5 s of speech (three chunks) at 512x768, end to end, Pro with `text_encoder_cpu_offload=True`:

| Checkpoint | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|
| Lite-distill | 179 s | 105 s | 58 s | — |
| Pro-distill | 697 s | 387 s | 209 s | 129 s |

## Differences from the Diffusers pipeline

- The prompt is stripped of surrounding whitespace, as for every FastVideo model; the Diffusers `DEFAULT_PROMPT` ends
  with a space, which is one more token.
- `num_chunks`, `num_latent_frames` and `fps` are not request arguments: chunks follow the track, a chunk is 32 latent
  frames, and the video is generated at 25 fps.
With the same inputs and seed (and the cuDNN SDPA backend disabled in the Diffusers process, as FastVideo does on
import), every intermediate matches the Diffusers modular pipeline bit for bit: prompt, pooled and speech embeddings,
the reference latent and each chunk's latents.

## Memory and speed

Measured on one H100 80 GB, 11.5 s of speech (three chunks) at 512x768, end to end including encoding and decoding:

| Checkpoint | Offload | Time | Peak memory |
|---|---|---|---|
| Lite-distill | none | 179 s | 65 GiB |
| Pro-distill | `text_encoder_cpu_offload=True` | 697 s | 78 GiB |

Pro-distill does not fit next to the 7B Omni encoder; offload the text encoder as above. The VAE decodes a chunk in
temporal tiles (16 frames, stride 12) as the Diffusers VAE does by default; the HD config adds spatial tiles.
