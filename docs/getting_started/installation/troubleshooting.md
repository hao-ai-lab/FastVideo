# Installation troubleshooting

Start with the [hardware and runtime guide](../hardware.md) and a
[cookbook recipe](../../cookbook/index.md) for your checkpoint. Use the
[DGX Spark](spark.md), [Apple Silicon](mlx.md), or [AMD ROCm](amd.md) guide
for platform-specific checks. The commands below are for NVIDIA CUDA on
Linux or WSL 2.

## PyTorch cannot see the GPU

Run these checks in the same environment that launches FastVideo. If you use
a container, run them inside it.

```bash
nvidia-smi
python - <<'PY'
import sys

import torch

print("Python:", sys.executable)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPUs:", torch.cuda.device_count())
PY
```

- If the driver cannot see the GPU on native Linux, check the driver before
  reinstalling FastVideo. If the host works but the container does not, check
  that the container was granted GPU access.
- If `nvidia-smi` sees the GPU but `torch.version.cuda` is `None`, check
  that you are using the NVIDIA PyTorch build in the intended Python
  environment. Follow the [CUDA installation guide](gpu.md) to select the
  matching wheel.
- If PyTorch has a CUDA build but reports no available GPU, check driver
  compatibility and whether `CUDA_VISIBLE_DEVICES` hides the device.
  The CUDA version in `nvidia-smi` describes driver support; it is not the
  CUDA version of the PyTorch wheel.

### WSL hangs or GPU detection differs from native Linux

Check `wsl --list --verbose` in PowerShell and use a WSL 2 distribution.
Install the NVIDIA driver on the Windows host, not inside the distribution.
See the [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
for driver and toolkit setup. If the checks above pass but generation hangs,
retry the recipe for the same checkpoint and record the last log line.
[#919](https://github.com/hao-ai-lab/FastVideo/issues/919) tracks a reported
WSL hang; GPU detection alone does not rule it out.

## An attention backend fails or appears to be ignored

Check the checkpoint's [cookbook recipe](../../cookbook/index.md) for its
required backend and the [optimization guide](../../inference/optimizations.md)
for GPU and kernel requirements. The presence of a package does not mean it
provides a kernel for your GPU architecture, dtype, or model.

An explicit `attention_backend` in the runtime configuration takes precedence
over `FASTVIDEO_ATTENTION_BACKEND`. Individual components may also restrict
the allowed backends. Check the startup logs for the backend actually used
by the failing component; different components can use different backends.
See [#1254](https://github.com/hao-ai-lab/FastVideo/issues/1254).

For example, the [FastWan2.1 1.3B recipe](../../cookbook/wan.md) requires
`FASTVIDEO_ATTENTION_BACKEND=VIDEO_SPARSE_ATTN` and the matching
`fastvideo-kernel` installation. Check the recipe before treating a weight
mapping error as a bad download, as in
[#1146](https://github.com/hao-ai-lab/FastVideo/issues/1146). For checkpoints
that support dense attention, Torch SDPA is a useful comparison when an
optional kernel fails; it is not a replacement for a required sparse backend.

## The model runs out of GPU memory

1. Check free memory and other processes with `nvidia-smi`. Compare the exact
   checkpoint, resolution, duration, and GPU count with the recipe.
2. If loading fails, try a supported smaller or quantized checkpoint or
   follow the recipe's [offloading options](../../inference/offloading.md).
   Offloading trades host memory and data transfers for lower GPU memory use.
3. If generation fails after loading, try a smaller supported resolution or
   fewer frames. For failures during decoding, check whether the recipe
   supports VAE tiling or offloading. Changing resolution or duration will
   not fix a checkpoint that cannot be loaded into memory.

## Report a setup failure

Include the exact command or configuration, checkpoint ID, GPU and operating
system, and the first error or last log line before a hang. Follow
[Debugging](../../utilities/debugging.md) to collect environment information.
