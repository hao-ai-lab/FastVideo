# AnyFlow Wan2.1 text-to-video

FastVideo loads the [published NVIDIA AnyFlow Wan2.1 1.3B checkpoint](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers)
directly. AnyFlow conditions each denoising pass on the current and next
timesteps, so the same distilled weights can generate with different step
counts.

Run the [example](https://github.com/hao-ai-lab/FastVideo/blob/main/examples/inference/basic/basic_wan_anyflow.py)
on a single CUDA GPU:

```bash
python examples/inference/basic/basic_wan_anyflow.py --output video_samples
```

The default recipe generates 81 frames at 480×832 and 16 FPS in four
denoising passes. Use `--steps 1` or `--steps 8` to change the sampling budget.
Keep guidance at 1.0: guidance is already fused into the released weights.
Custom sizes must be multiples of 16 in both dimensions and use a frame
count of the form `4n + 1`.

For HTTP inference, use the [AnyFlow Cookbook recipe](../cookbook/wan.md) or
start the single-GPU baseline:

```bash
fastvideo serve --config examples/serving/openai_wan_anyflow_1_3b.yaml
```

The baseline uses Torch SDPA and offloads the text encoder to CPU. Its
minimum VRAM is not established. See the [distillation guide](../distillation/anyflow.md)
for training.

The released weights are subject to the model card's
[NVIDIA One-Way Noncommercial License](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers#license).
