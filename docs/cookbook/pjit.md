# Pyramid-JiT recipes

<RecipeFamily family="pjit" />

Open the model card to edit and download the text-to-image YAML. The default
recipe generates one 1024 × 1024 PNG from a caption.

Follow the [CUDA installation guide](../getting_started/installation/gpu.md)
and run the copied command from a FastVideo checkout. The YAML configures one
GPU. CUDA image parity and minimum VRAM are pending.

See the [inference guide](../inference/pjit.md) for local checkpoint paths,
batch generation, and the measured PyTorch MPS results.
