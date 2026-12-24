# Pyramid-JiT 21K text to image

Pyramid-JiT 21K is Linum's 2.18B-parameter pixel-space diffusion transformer.
The FastVideo preview takes a caption and generates a batch of RGB images on one device.
The default batch size is one.
[Model card](https://huggingface.co/Linum-AI/pjit-21k)

Write a detailed caption of roughly 50–80 words. FastVideo passes the caption directly
to the text encoder, so you can run the model without a prompt-rewriting service.
Choose a subject that works without lettering. Linum filtered rendered text from training
and reports that the checkpoint struggles with signs, posters, and text in images.
[Linum's caption guidance](https://github.com/Linum-AI/pjit-21k#your-own-prompts)

## Run inference

Set `generator.pipeline.workload_type` to `t2i` when creating your own config.
Both examples below already set it.

Run these from a FastVideo source checkout with its PyTorch dependencies installed.
On Apple silicon the example uses PyTorch MPS. Both commands select Torch SDPA,
the attention backend used in the validated run.

```bash
FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA \
  fastvideo generate --config examples/inference/basic/pjit_21k_t2i.yaml
```

The [YAML example](../../examples/inference/basic/pjit_21k_t2i.yaml) saves
`outputs/pjit/teapot.png`. To change the caption or dimensions from the shell, use the
[Python example](../../examples/inference/basic/basic_pjit_21k.py).

```bash
caption='A blue ceramic teapot sits on folded linen by a kitchen window.
Morning light catches the rim of the lid and casts a soft shadow across the warm wooden table.
The glaze has fine speckles, and a half-filled cup sits beside the teapot.
Beyond the glass, the garden is out of focus in soft shades of green.'

FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA \
  python examples/inference/basic/basic_pjit_21k.py \
  --prompt "$caption" --width 1024 --height 1024 --seed 2 --output outputs/pjit/image.png
```

This command generates two variations of the YAML example's caption in one denoising run.

```bash
FASTVIDEO_ATTENTION_BACKEND=TORCH_SDPA \
  fastvideo generate --config examples/inference/basic/pjit_21k_t2i.yaml \
    --request.sampling.seed 2 --request.sampling.num_videos_per_prompt 2
```

The Python example accepts the equivalent `--seed 2 --num-images 2`. Each image
has its own noise draw. The YAML example saves one PNG grid at `outputs/pjit/teapot.png`,
with seed 2 on the left and seed 3 on the right. With `return_frames=True`,
`result.frames` contains the grid. Larger batches use more device memory. To reproduce
exact pixels, keep the batch size as well as the seed and backend fixed.

In Python, a request mapping inherits the PJiT preset.

```python
result = generator.generate({
    "prompt": caption,
    "sampling": {"seed": 2, "num_videos_per_prompt": 2},
    "output": {"output_path": "outputs/pjit/image.png", "save_video": True},
})
print(result.video_path)
```

If you construct `SamplingConfig` directly, set `num_frames=1` for still images
and supply the dimensions and guidance scale you want.

Both examples download the original Linum checkpoint and the separate
[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) checkpoint on first use.
For a manual download, keep Linum's `config.json` and `model.safetensors` together
in a directory named `pjit-21k` and pass `--model-path /path/to/pjit-21k`.
FastVideo also recognizes the standard Hugging Face cache snapshot path.
Pass `--qwen-model-path` with the Qwen snapshot directory containing its
configuration, tokenizer, and weight shards.
The YAML equivalents are `generator.model_path` and `generator.pipeline.experimental.qwen_model_path`.
The examples use lazy loading to release Qwen after text encoding before loading the image transformer.

To load replacement transformer weights, set `generator.pipeline.components.transformer_weights`
to a local `.safetensors` file or a directory of shards. The weights must be FP32 and match
the architecture in `generator.model_path`'s `config.json`.

## Sampling and image sizes

The `pjit_21k` preset starts from noise at scale 4 and runs 50 Euler steps with
adaptive projected guidance at scale 15 and an empty negative caption. It defaults
to a 1024 × 1024 image and seed 0. The checked-in YAML sets seed 2.

Use `request.sampling.num_inference_steps` to change the number of uniformly spaced
Euler steps and `request.sampling.guidance_scale` to change the strength of adaptive
projected guidance. The transformer keeps FP32 weights and runs with BF16 autocast.
The Qwen tokenizer truncates each caption, including chat-template tokens, to 256
tokens by default. Set `request.sampling.max_sequence_length` to use a shorter limit.

| Aspect ratio | Width × height |
| --- | ---: |
| Square | 1024 × 1024 |
| Tall | 864 × 1216 |
| 4:3 | 1152 × 864 |
| 3:2 | 1248 × 832 |
| 16:9 | 1280 × 720 |

These are the sizes used to train the released model. P-JiT draws initial noise
with seeded `torch.randn` on the active CUDA device. On MPS it draws the noise on
CPU and transfers it to the device. A seed can produce different images across
GPU models or platforms.

## Validation

During development, the seed-2 portrait and a two-image batch with seeds 2 and 3
were checked at 864 × 1216 and 50 steps on an Apple M5 Pro with 48 GB of unified memory,
PyTorch 2.12.0, Transformers 5.15.1, and Torch SDPA. Each image matched every
RGB pixel of its counterpart from the MPS-adapted Linum sampler at the same
batch size (MS-SSIM 1.0). Both implementations drew initial noise on CPU and
ran FP64 operations on CPU.

Comparison against Linum's CUDA generator with `--native_noise`, the target-GPU SSIM
baseline, FlashAttention parity, and minimum device memory are pending. See the
[validation runbook](../../tests/local_tests/pjit/README.md) for pinned revisions
and commands for the CUDA comparison.
