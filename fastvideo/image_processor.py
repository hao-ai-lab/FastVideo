# SPDX-License-Identifier: Apache-2.0
"""
Minimal image processing utilities for FastVideo.
This module provides lightweight image preprocessing without external dependencies beyond PyTorch/NumPy/PIL.
"""

import numpy as np
import PIL.Image
import torch


class ImageProcessor:
    """
    Lightweight alternative to diffusers.VideoProcessor: PIL/NumPy/tensor image to a resized tensor in [-1, 1].

    Args:
        vae_scale_factor: Target dimensions are rounded down to multiples of this value.
    """

    def __init__(self, vae_scale_factor: int = 8) -> None:
        self.vae_scale_factor = vae_scale_factor

    def preprocess(
        self,
        image: PIL.Image.Image | np.ndarray | torch.Tensor,
        height: int | None = None,
        width: int | None = None,
    ) -> torch.Tensor:
        """
        Preprocess an image to a (1, C, height, width) tensor with values in [-1, 1] (C is 1 for grayscale).

        ``height`` and ``width`` default to the image's own size.
        """
        if isinstance(image, PIL.Image.Image):
            return self._preprocess_pil(image, height, width)
        if isinstance(image, np.ndarray):
            return self._preprocess_numpy(image, height, width)
        if isinstance(image, torch.Tensor):
            return self._preprocess_tensor(image, height, width)
        raise ValueError(f"Unsupported image type: {type(image)}. "
                         "Supported types: PIL.Image.Image, np.ndarray, torch.Tensor")

    def _target_size(self, height: int | None, width: int | None, image_height: int,
                     image_width: int) -> tuple[int, int]:
        height = image_height if height is None else height
        width = image_width if width is None else width
        return height - (height % self.vae_scale_factor), width - (width % self.vae_scale_factor)

    def _preprocess_pil(
        self,
        image: PIL.Image.Image,
        height: int | None = None,
        width: int | None = None,
    ) -> torch.Tensor:
        height, width = self._target_size(height, width, image.height, image.width)
        image = image.resize((width, height), resample=PIL.Image.Resampling.LANCZOS)
        image_np = np.array(image, dtype=np.float32) / 255.0
        return self._normalize_to_tensor(np.expand_dims(image_np, axis=-1) if image_np.ndim == 2 else image_np)

    def _preprocess_numpy(
        self,
        image: np.ndarray,
        height: int | None = None,
        width: int | None = None,
    ) -> torch.Tensor:
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got {image.ndim}D")
        if image.dtype != np.uint8:
            # Assume normalized [0, 1] or similar
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        return self._preprocess_pil(PIL.Image.fromarray(image), height, width)

    def _preprocess_tensor(
        self,
        image: torch.Tensor,
        height: int | None = None,
        width: int | None = None,
    ) -> torch.Tensor:
        if image.ndim == 2:  # (H, W)
            image = image.unsqueeze(0)
        elif image.ndim != 3:
            raise ValueError(f"Expected 2D or 3D tensor, got {image.ndim}D")
        elif image.shape[0] not in (1, 3, 4):  # Likely (H, W, C)
            image = image.permute(2, 0, 1)
        height, width = self._target_size(height, width, image.shape[1], image.shape[2])

        image = image.unsqueeze(0)  # (1, C, H, W)
        image = torch.nn.functional.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
        if image.max() > 1.0:  # Assume [0, 255] range
            image = image / 255.0
        return 2.0 * image - 1.0

    def _normalize_to_tensor(self, image_np: np.ndarray) -> torch.Tensor:
        """Convert a (H, W) or (H, W, C) array in [0, 1] to a (1, C, H, W) tensor in [-1, 1]."""
        if image_np.ndim == 2:  # grayscale
            tensor = torch.from_numpy(image_np).unsqueeze(0)
        elif image_np.ndim == 3:
            tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        else:
            raise ValueError(f"Expected 2D or 3D array, got {image_np.ndim}D")
        return 2.0 * tensor.unsqueeze(0) - 1.0

    def _preprocess_cosmos25(
        self,
        image: PIL.Image.Image | np.ndarray | torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """
        Cosmos-Predict2.5-style preprocessing for image2world: aspect-preserving resize so that both dims cover the
        target, center crop to (height, width), and normalize to a (1, 3, height, width) tensor in [-1, 1].
        """
        if not isinstance(image, PIL.Image.Image):
            # Reuse the generic preprocess for non-PIL inputs.
            return self.preprocess(image, height=height, width=width)

        # Ensure RGB (official uses torchvision.to_tensor on PIL, which yields C=3 for RGB inputs)
        image = image.convert("RGB")
        height, width = self._target_size(height, width, height, width)

        orig_w, orig_h = image.size
        # Scale so that resized image fully covers the target box (like official resize_input()).
        scale = max(width / float(orig_w), height / float(orig_h))
        resized_w = int(np.ceil(scale * orig_w))
        resized_h = int(np.ceil(scale * orig_h))
        image = image.resize((resized_w, resized_h), resample=PIL.Image.Resampling.BILINEAR)

        # Center crop
        left = max(0, (resized_w - width) // 2)
        top = max(0, (resized_h - height) // 2)
        image = image.crop((left, top, left + width, top + height))
        return self._normalize_to_tensor(np.array(image, dtype=np.float32) / 255.0)
