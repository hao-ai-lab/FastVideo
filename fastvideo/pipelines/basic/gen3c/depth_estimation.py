# SPDX-License-Identifier: Apache-2.0
# Ported from NVIDIA GEN3C: cosmos_predict1/diffusion/inference/gen3c_single_image.py
"""MoGe-based monocular depth estimation for GEN3C 3D cache conditioning."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from fastvideo.logger import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    from moge.model.v1 import MoGeModel
else:
    MoGeModel = Any


def load_moge_model(
    model_name: str = "Ruicheng/moge-vitl",
    device: str | torch.device = "cuda",
) -> MoGeModel:
    """Load MoGe depth estimation model from HuggingFace."""
    try:
        from moge.model.v1 import MoGeModel
    except ImportError as exc:
        raise ImportError("MoGe is required for GEN3C 3D cache conditioning. "
                          "Install it with: uv pip install git+https://github.com/microsoft/MoGe.git. "
                          "If import fails with libGL.so.1, install system deps: "
                          "sudo apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender1") from exc

    logger.info("Loading MoGe depth model: %s", model_name)
    model = MoGeModel.from_pretrained(model_name).to(device)
    model.eval()
    logger.info("MoGe model loaded successfully")
    return model


def predict_depth_from_path(
    image_path: str,
    target_h: int,
    target_w: int,
    device: torch.device,
    moge_model: MoGeModel,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict depth, intrinsics, and mask from an image file path (any format cv2 supports).

    Returns:
        image: (1, 1, 3, target_h, target_w) image tensor in [-1, 1].
        depth: (1, 1, 1, target_h, target_w) depth map.
        mask: (1, 1, 1, target_h, target_w) confidence mask.
        w2c: (1, 1, 4, 4) world-to-camera matrix (identity).
        intrinsics: (1, 1, 3, 3) camera intrinsics.
    """
    import cv2

    input_image_bgr = cv2.imread(image_path)
    if input_image_bgr is None:
        raise FileNotFoundError(f"Input image not found: {image_path}")
    input_image_rgb = cv2.cvtColor(input_image_bgr, cv2.COLOR_BGR2RGB)
    return _predict_depth_core(input_image_rgb, target_h, target_w, device, moge_model)


def predict_depth_from_tensor(
    image_tensor: torch.Tensor,
    moge_model: MoGeModel,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict (1, 1, H, W) depth and mask from a (C, H, W) image in [0, 1] (for autoregressive generation)."""
    moge_output = moge_model.infer(image_tensor)
    depth = torch.nan_to_num(moge_output["depth"].unsqueeze(0).unsqueeze(0), nan=1e4).clamp(min=0, max=1e4)
    mask = moge_output["mask"].unsqueeze(0).unsqueeze(0)
    return torch.where(mask == 0, torch.tensor(1000.0, device=depth.device), depth), mask


def _predict_depth_core(
    input_image_rgb: np.ndarray,
    target_h: int,
    target_w: int,
    device: torch.device,
    moge_model: MoGeModel,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import cv2

    # MoGe runs at fixed resolution for best results
    depth_pred_h, depth_pred_w = 720, 1280
    size = (target_h, target_w)

    resized = cv2.resize(input_image_rgb, (depth_pred_w, depth_pred_h))
    img_tensor = torch.tensor(resized / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)

    moge_output = moge_model.infer(img_tensor)
    depth_hw, mask_hw = moge_output["depth"], moge_output["mask"]
    # Replace invalid depth with large value
    depth_hw = torch.where(mask_hw == 0, torch.tensor(1000.0, device=depth_hw.device), depth_hw)

    # Normalized intrinsics -> MoGe pixel coordinates -> target resolution
    intrinsics = moge_output["intrinsics"].clone()
    for row, pred_size, target_size in ((0, depth_pred_w, target_w), (1, depth_pred_h, target_h)):
        for col in (row, 2):  # focal length, principal point
            intrinsics[row, col] *= pred_size
            intrinsics[row, col] *= target_size / pred_size

    depth = F.interpolate(depth_hw.unsqueeze(0).unsqueeze(0), size=size, mode='bilinear', align_corners=False)
    mask = F.interpolate(mask_hw.unsqueeze(0).unsqueeze(0).to(torch.float32), size=size, mode='nearest')
    image = F.interpolate(img_tensor.unsqueeze(0), size=size, mode='bilinear', align_corners=False)

    return (
        (image * 2 - 1).unsqueeze(1),
        torch.nan_to_num(depth.unsqueeze(0), nan=1e4).clamp(min=0, max=1e4),
        mask.to(torch.bool).unsqueeze(0),
        torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0),
        intrinsics.unsqueeze(0).unsqueeze(0),
    )
