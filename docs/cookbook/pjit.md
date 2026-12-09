# Pyramid-JiT recipes

<RecipeFamily family="pjit" />

Open the model card to edit and download the text-to-image YAML. The default
recipe generates one 1024 × 1024 PNG from a caption.

## Run on Apple Silicon

In a FastVideo checkout with PJiT support, install the package in a Python 3.12
environment and confirm that PyTorch can use Metal.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
python -c "import torch; print(torch.backends.mps.is_available())"
```

When the check prints `True`, run the launch command from the model card. See
the [inference guide](../inference/pjit.md) for local checkpoint paths, batch
generation, and the measured MPS results.
