# SPDX-License-Identifier: Apache-2.0
"""
This module implements the 3D cache system for GEN3C video generation with camera control.
The cache maintains a point cloud representation of the scene, enabling:
- Unprojecting depth maps to 3D world points
- Forward warping rendered views to new camera poses
- Managing multiple frame buffers for temporal consistency
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange

_CACHE_DIMS = ("B", "F", "N", "V", "C", "H", "W")


def inverse_with_conversion(mtx: torch.Tensor) -> torch.Tensor:
    """Compute matrix inverse with float32 conversion for numerical stability."""
    return torch.linalg.inv(mtx.to(torch.float32)).to(mtx.dtype)


def create_grid(b: int, h: int, w: int, device: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create a dense grid of (x, y) coordinates of shape (b, 2, h, w)."""
    x = torch.arange(0, w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    y = torch.arange(0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
    return torch.cat([x, y], dim=1)


def unproject_points(
    depth: torch.Tensor,
    w2c: torch.Tensor,
    intrinsic: torch.Tensor,
    is_depth: bool = True,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unproject a (b, 1, h, w) depth map to (b, h, w, 3) world points; pixels outside ``mask`` stay zero.

    ``is_depth`` selects z-depth; otherwise ``depth`` is the distance to the camera. ``mask`` is
    (b, h, w) or (b, 1, h, w) and defaults to the positive depths.
    """
    b, _, h, w = depth.shape
    device, dtype = depth.device, depth.dtype
    out_points = torch.zeros((b, h, w, 3), device=device, dtype=dtype)

    if mask is None:
        mask = depth > 0
    if mask.dim() == depth.dim() and mask.shape[1] == 1:
        mask = mask[:, 0]
    idx = torch.nonzero(mask)
    if idx.numel() == 0:
        return out_points
    b_idx, y_idx, x_idx = idx[:, 0], idx[:, 1], idx[:, 2]

    x, y = x_idx.to(dtype), y_idx.to(dtype)
    pos = torch.stack([x, y, torch.ones_like(x)], dim=1).unsqueeze(-1)  # (N, 3, 1)
    rays = torch.matmul(inverse_with_conversion(intrinsic)[b_idx], pos)  # (N, 3, 1)
    if not is_depth:
        rays = rays / (torch.norm(rays, dim=1, keepdim=True) + 1e-8)
    points = depth[b_idx, 0, y_idx, x_idx].view(-1, 1, 1) * rays

    points = torch.cat([points, torch.ones((points.shape[0], 1, 1), device=device, dtype=dtype)], dim=1)  # (N, 4, 1)
    out_points[b_idx, y_idx, x_idx, :] = torch.matmul(inverse_with_conversion(w2c)[b_idx], points)[:, :3, 0]
    return out_points


def project_points(
    world_points: torch.Tensor,
    w2c: torch.Tensor,
    intrinsic: torch.Tensor,
) -> torch.Tensor:
    """Project (b, h, w, 3) world points to (b, h, w, 3, 1) homogeneous pixel coordinates (x, y, z)."""
    world_points = world_points.unsqueeze(-1)  # (b, h, w, 3, 1)
    b, h, w, _, _ = world_points.shape
    ones = torch.ones((b, h, w, 1, 1), device=world_points.device, dtype=world_points.dtype)
    camera_points = torch.matmul(w2c[:, None, None], torch.cat([world_points, ones], dim=3))[:, :, :, :3]
    return torch.matmul(intrinsic[:, None, None], camera_points)


def bilinear_splatting(
    frame1: torch.Tensor,
    mask1: torch.Tensor | None,
    depth1: torch.Tensor,
    flow12: torch.Tensor,
    flow12_mask: torch.Tensor | None = None,
    is_image: bool = False,
    depth_weight_scale: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear splatting for forward warping.

    Args:
        frame1: (b, c, h, w) source frame
        mask1: (b, 1, h, w) valid pixel mask (1 for known, 0 for unknown)
        depth1: (b, 1, h, w) depth map
        flow12: (b, 2, h, w) optical flow from frame1 to frame2
        flow12_mask: (b, 1, h, w) flow validity mask
        is_image: If True, output will be clipped to (-1, 1) range
        depth_weight_scale: Scale factor for depth weighting

    Returns the (b, c, h, w) warped frame and its (b, 1, h, w) validity mask.
    """
    b, c, h, w = frame1.shape
    device, dtype = frame1.device, frame1.dtype
    if mask1 is None:
        mask1 = torch.ones(size=(b, 1, h, w), device=device, dtype=dtype)
    if flow12_mask is None:
        flow12_mask = torch.ones(size=(b, 1, h, w), device=device, dtype=dtype)

    # One pixel of padding on each side collects the splats that leave the frame.
    pos = flow12 + create_grid(b, h, w, device=device, dtype=dtype) + 1
    x, y = pos[:, 0].clamp(0, w + 1), pos[:, 1].clamp(0, h + 1)
    x0, y0 = torch.floor(pos[:, 0]).long().clamp(0, w + 1), torch.floor(pos[:, 1]).long().clamp(0, h + 1)
    x1, y1 = torch.ceil(pos[:, 0]).long().clamp(0, w + 1), torch.ceil(pos[:, 1]).long().clamp(0, h + 1)

    # Depth weighting for occlusion handling
    log_depth1 = torch.log1p(torch.clamp(depth1, min=0))
    exponent = log_depth1 / (log_depth1.max() + 1e-7) * depth_weight_scale
    max_exponent = 80.0 if dtype in [torch.float32, torch.bfloat16] else 10.0
    depth_weights = torch.exp(torch.clamp(exponent, max=max_exponent)) + 1e-7

    warped_frame = torch.zeros(size=(b, h + 2, w + 2, c), dtype=dtype, device=device)
    warped_weights = torch.zeros(size=(b, h + 2, w + 2, 1), dtype=dtype, device=device)
    frame1_cl = frame1.permute(0, 2, 3, 1)
    batch_indices = torch.arange(b, device=device, dtype=torch.long)[:, None, None]

    north, south, west, east = 1 - (y - y0), 1 - (y1 - y), 1 - (x - x0), 1 - (x1 - x)
    for yi, xi, prox_y, prox_x in ((y0, x0, north, west), (y1, x0, south, west), (y0, x1, north, east), (y1, x1, south,
                                                                                                         east)):
        prox_weight = (prox_y * prox_x).unsqueeze(1)
        weight = (prox_weight * mask1 * flow12_mask / depth_weights).permute(0, 2, 3, 1)
        warped_frame.index_put_((batch_indices, yi, xi), frame1_cl * weight, accumulate=True)
        warped_weights.index_put_((batch_indices, yi, xi), weight, accumulate=True)

    frame = warped_frame.permute(0, 3, 1, 2)[:, :, 1:-1, 1:-1]
    weights = torch.nan_to_num(warped_weights.permute(0, 3, 1, 2)[:, :, 1:-1, 1:-1], nan=1000.0)
    mask = weights > 0
    empty = torch.tensor(-1 if is_image else 0, dtype=dtype, device=device)
    warped_frame2 = torch.where(mask, frame / weights, empty)
    if is_image:
        warped_frame2 = torch.clamp(warped_frame2, min=-1, max=1)
    return warped_frame2, mask.to(frame1)


def forward_warp(
    frame1: torch.Tensor,
    mask1: torch.Tensor | None,
    depth1: torch.Tensor | None,
    transformation1: torch.Tensor | None,
    transformation2: torch.Tensor,
    intrinsic1: torch.Tensor | None,
    intrinsic2: torch.Tensor | None,
    is_image: bool = True,
    is_depth: bool = True,
    render_depth: bool = False,
    world_points1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Forward warp frame1 to a new view defined by transformation2.

    Args:
        frame1: (b, c, h, w) source frame in range [-1, 1] for images
        mask1: (b, 1, h, w) valid pixel mask
        depth1: (b, 1, h, w) depth map (required if world_points1 is None)
        transformation1: (b, 4, 4) source camera w2c (required if depth1 is provided)
        transformation2: (b, 4, 4) target camera w2c
        intrinsic1: (b, 3, 3) source camera intrinsics
        intrinsic2: (b, 3, 3) target camera intrinsics
        is_image: If True, output will be clipped to (-1, 1)
        is_depth: If True, depth1 is z-depth; if False, it's distance
        render_depth: If True, also return the warped depth map
        world_points1: (b, h, w, 3) pre-computed world points (alternative to depth1)

    Returns:
        warped_frame2: (b, c, h, w) warped frame
        mask2: (b, 1, h, w) validity mask
        warped_depth2: (b, h, w) warped depth (if render_depth=True)
        flow12: (b, 2, h, w) optical flow
    """
    device, dtype = frame1.device, frame1.dtype
    b, _, h, w = frame1.shape
    if mask1 is None:
        mask1 = torch.ones(size=(b, 1, h, w), device=device, dtype=dtype)
    if intrinsic2 is None:
        assert intrinsic1 is not None
        intrinsic2 = intrinsic1.clone()

    if world_points1 is not None:
        assert world_points1.shape == (b, h, w, 3)
    else:
        assert depth1 is not None and transformation1 is not None
        assert depth1.shape == (b, 1, h, w)
        depth1 = torch.clamp(torch.nan_to_num(depth1, nan=1e4), min=0, max=1e4)
        world_points1 = unproject_points(depth1, transformation1, intrinsic1, is_depth=is_depth)
    trans_points1 = project_points(world_points1, transformation2, intrinsic2)

    # Filter points behind camera
    trans_depth1 = trans_points1[:, :, :, 2, 0].unsqueeze(1)
    mask1 = mask1 * (trans_depth1 > 0)
    trans_coordinates = trans_points1[:, :, :, :2, 0] / (trans_points1[:, :, :, 2:3, 0] + 1e-7)
    flow12 = trans_coordinates.permute(0, 3, 1, 2) - create_grid(b, h, w, device=device, dtype=dtype)

    warped_frame2, mask2 = bilinear_splatting(frame1, mask1, trans_depth1, flow12, None, is_image=is_image)
    warped_depth2 = None
    if render_depth:
        warped_depth2 = bilinear_splatting(trans_depth1, mask1, trans_depth1, flow12, None, is_image=False)[0][:, 0]
    return warped_frame2, mask2, warped_depth2, flow12


def reliable_depth_mask_range_batch(
    depth: torch.Tensor,
    window_size: int = 5,
    ratio_thresh: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mark pixels of a (b, h, w) or (b, 1, h, w) depth map whose local depth range is a small share of the local mean.

    ``window_size`` must be odd.
    """
    assert window_size % 2 == 1, "Window size must be odd."
    if depth.dim() == 3:
        depth = depth.unsqueeze(1)
    elif depth.dim() != 4:
        raise ValueError("depth tensor must be of shape (b, h, w) or (b, 1, h, w)")

    window = {"kernel_size": window_size, "stride": 1, "padding": window_size // 2}
    local_max = F.max_pool2d(depth, **window)
    local_min = -F.max_pool2d(-depth, **window)
    ratio = (local_max - local_min) / (F.avg_pool2d(depth, **window) + eps)
    return (ratio < ratio_thresh) & (depth > 0)


class Cache3DBase:
    """Base class for 3D cache management.

    The cache keeps ``input_image`` (RGB), ``input_points`` (world coordinates per pixel) and
    ``input_mask`` (validity per pixel, or None) on the CPU in B x F x N x V x ... layout.
    """

    def __init__(
        self,
        input_image: torch.Tensor,
        input_depth: torch.Tensor,
        input_w2c: torch.Tensor,
        input_intrinsics: torch.Tensor,
        input_mask: torch.Tensor | None = None,
        input_format: list[str] | None = None,
        input_points: torch.Tensor | None = None,
        weight_dtype: torch.dtype = torch.float32,
        is_depth: bool = True,
        device: str = "cuda",
        filter_points_threshold: float = 1.0,
    ):
        """Initialize the 3D cache.

        Args:
            input_image: Input image tensor, laid out as ``input_format`` says
            input_depth: Depth map tensor
            input_w2c: World-to-camera transformation matrix
            input_intrinsics: Camera intrinsic matrix
            input_mask: Optional validity mask
            input_format: Dimension labels for input_image (default ['B', 'C', 'H', 'W'])
            input_points: Pre-computed 3D world points (alternative to depth)
            weight_dtype: Data type for computations
            is_depth: If True, input_depth is z-depth; if False, it's distance
            device: Computation device
            filter_points_threshold: Threshold for filtering unreliable depth
        """
        self.weight_dtype = weight_dtype
        self.is_depth = is_depth
        self.device = device
        self.filter_points_threshold = filter_points_threshold

        if input_format is None:
            assert input_image.dim() == 4
            input_format = ["B", "C", "H", "W"]
        dim_index = {dim: idx for idx, dim in enumerate(input_format)}
        input_shape = input_image.shape
        if input_mask is not None:
            input_image = torch.cat([input_image, input_mask], dim=dim_index.get("C"))

        b, f, n, v = (input_shape[dim_index[dim]] if dim in dim_index else 1 for dim in "BFNV")
        h, w = (input_shape[dim_index[dim]] if dim in dim_index else None for dim in "HW")

        # Reorder dimensions to B x F x N x V x C x H x W
        input_image = input_image.permute(*(dim_index[dim] for dim in _CACHE_DIMS if dim in dim_index))
        for i, dim in enumerate(_CACHE_DIMS):
            if dim not in dim_index:
                input_image = input_image.unsqueeze(i)

        self.input_mask = None
        if input_mask is not None:
            self.input_mask = input_image[:, :, :, :, 3:].to("cpu")
            input_image = input_image[:, :, :, :, :3]
        self.input_image = input_image.to(weight_dtype).to("cpu")

        if input_points is not None:
            self.input_points = input_points.reshape(b, f, n, v, h, w, 3).to("cpu")
            self.input_depth = None
        else:
            input_depth = torch.clamp(torch.nan_to_num(input_depth, nan=100), min=0, max=100)
            if weight_dtype == torch.float16:
                input_depth = torch.clamp(input_depth, max=70)
            points = unproject_points(
                input_depth.reshape(-1, 1, h, w),
                input_w2c.reshape(-1, 4, 4),
                input_intrinsics.reshape(-1, 3, 3),
                is_depth=self.is_depth,
            )
            self.input_points = points.to(weight_dtype).reshape(b, f, n, v, h, w, 3).to("cpu")
            self.input_depth = input_depth

        # Filter unreliable depth
        if self.filter_points_threshold < 1.0 and input_depth is not None:
            depth_mask = reliable_depth_mask_range_batch(input_depth.reshape(-1, 1, h, w),
                                                         ratio_thresh=self.filter_points_threshold)
            depth_mask = depth_mask.reshape(b, f, n, v, 1, h, w)
            if self.input_mask is None:
                self.input_mask = depth_mask.to("cpu")
            else:
                self.input_mask = self.input_mask * depth_mask.to(self.input_mask.device)

    def update_cache(self, **kwargs):
        """Update the cache with new frames. To be implemented by subclasses."""
        raise NotImplementedError

    def input_frame_count(self) -> int:
        """Return the number of frames in the cache."""
        return self.input_image.shape[1]

    def render_cache(
        self,
        target_w2cs: torch.Tensor,
        target_intrinsics: torch.Tensor,
        render_depth: bool = False,
        start_frame_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render the cached 3D points from new camera viewpoints.

        Args:
            target_w2cs: (b, F_target, 4, 4) target camera transformations
            target_intrinsics: (b, F_target, 3, 3) target camera intrinsics
            render_depth: If True, return depth instead of RGB
            start_frame_idx: Starting frame index in the cache

        Returns:
            pixels: (b, F_target, N, c, h, w) rendered images, or (b, F_target, N, h, w) depth
            masks: (b, F_target, N, 1, h, w) validity masks
        """
        bs, f, _, _ = target_w2cs.shape
        b, _, n, v, c, h, w = self.input_image.shape
        assert bs == b

        target_w2cs = target_w2cs.reshape(b, f, 1, 4, 4).expand(b, f, n, 4, 4).reshape(-1, 4, 4)
        target_intrinsics = target_intrinsics.reshape(b, f, 1, 3, 3).expand(b, f, n, 3, 3).reshape(-1, 3, 3)

        frames = slice(start_frame_idx, start_frame_idx + f)
        images = self.input_image[:, frames].expand(b, f, n, v, c, h, w)
        points = self.input_points[:, frames].expand(b, f, n, v, h, w, 3)
        cached_masks = None
        if self.input_mask is not None:
            cached_masks = self.input_mask[:, frames].expand(b, f, n, v, 1, h, w).reshape(-1, 1, h, w)
        if v != 1:
            raise NotImplementedError("Multi-view rendering not yet supported")
        images, points = images.reshape(-1, c, h, w), points.reshape(-1, h, w, 3)

        # Process in chunks for memory efficiency
        warp_chunk_size = 2
        warped_images, warped_masks, warped_depths = [], [], []
        for i in range(0, images.shape[0], warp_chunk_size):
            chunk = slice(i, i + warp_chunk_size)
            with torch.no_grad():
                image, mask, depth, _ = forward_warp(
                    images[chunk].to(self.device, non_blocking=True),
                    mask1=cached_masks[chunk].to(self.device, non_blocking=True) if cached_masks is not None else None,
                    depth1=None,
                    transformation1=None,
                    transformation2=target_w2cs[chunk],
                    intrinsic1=target_intrinsics[chunk],
                    intrinsic2=target_intrinsics[chunk],
                    render_depth=render_depth,
                    world_points1=points[chunk].to(self.device, non_blocking=True),
                )
                warped_images.append(image.to("cpu"))
                warped_masks.append(mask.to("cpu"))
                if render_depth:
                    warped_depths.append(depth.to("cpu"))
                torch.cuda.empty_cache()

        masks = rearrange(torch.cat(warped_masks, dim=0), "(b f n) c h w -> b f n c h w", b=bs, f=f, n=n)
        if render_depth:
            pixels = rearrange(torch.cat(warped_depths, dim=0), "(b f n) h w -> b f n h w", b=bs, f=f, n=n)
        else:
            pixels = rearrange(torch.cat(warped_images, dim=0), "(b f n) c h w -> b f n c h w", b=bs, f=f, n=n)
        return pixels.to(self.device), masks.to(self.device)


class Cache3DBuffer(Cache3DBase):
    """3D cache with a frame buffer for temporal consistency and optional noise augmentation."""

    def __init__(
        self,
        frame_buffer_max: int = 2,
        noise_aug_strength: float = 0.0,
        generator: torch.Generator | None = None,
        **kwargs,
    ):
        """Keep at most ``frame_buffer_max`` frames; ``noise_aug_strength`` applies per buffer.

        ``kwargs`` go to Cache3DBase.
        """
        super().__init__(**kwargs)
        self.frame_buffer_max = frame_buffer_max
        self.noise_aug_strength = noise_aug_strength
        self.generator = generator

    def update_cache(
        self,
        new_image: torch.Tensor,
        new_depth: torch.Tensor,
        new_w2c: torch.Tensor,
        new_mask: torch.Tensor | None = None,
        new_intrinsics: torch.Tensor | None = None,
    ):
        """Add one frame: (B, C, H, W) RGB, (B, 1, H, W) depth and mask, (B, 4, 4) w2c, (B, 3, 3) intrinsics."""
        new_image = new_image.to(self.weight_dtype).to(self.device)
        new_depth = new_depth.to(self.weight_dtype).to(self.device)
        new_w2c = new_w2c.to(self.weight_dtype).to(self.device)
        if new_intrinsics is not None:
            new_intrinsics = new_intrinsics.to(self.weight_dtype).to(self.device)

        new_depth = torch.clamp(torch.nan_to_num(new_depth, nan=1e4), min=0, max=1e4)
        b, _, _, _, _, h, w = self.input_image.shape
        new_points = unproject_points(new_depth, new_w2c, new_intrinsics, is_depth=self.is_depth).cpu()
        new_image = new_image.cpu()

        if self.filter_points_threshold < 1.0:
            depth_mask = reliable_depth_mask_range_batch(new_depth.reshape(-1, 1, h, w),
                                                         ratio_thresh=self.filter_points_threshold).reshape(b, 1, h, w)
            new_mask = depth_mask.to("cpu") if new_mask is None else new_mask * depth_mask.to(new_mask.device)
        if new_mask is not None:
            new_mask = new_mask.cpu()

        # Update buffer (newest frame first)
        if self.frame_buffer_max <= 1:
            self.input_image = new_image[:, None, None, None]
            self.input_points = new_points[:, None, None, None]
        elif self.input_image.shape[2] < self.frame_buffer_max:
            self.input_image = torch.cat([new_image[:, None, None, None], self.input_image], 2)
            self.input_points = torch.cat([new_points[:, None, None, None], self.input_points], 2)
            if self.input_mask is not None:
                self.input_mask = torch.cat([new_mask[:, None, None, None], self.input_mask], 2)
        else:
            self.input_image[:, :, 0] = new_image[:, None, None]
            self.input_points[:, :, 0] = new_points[:, None, None]
            if self.input_mask is not None:
                self.input_mask[:, :, 0] = new_mask[:, None, None]

    def render_cache(
        self,
        target_w2cs: torch.Tensor,
        target_intrinsics: torch.Tensor,
        render_depth: bool = False,
        start_frame_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render like Cache3DBase, on the device of ``target_w2cs``, then add the noise augmentation."""
        assert start_frame_idx == 0, "start_frame_idx must be 0 for Cache3DBuffer"

        output_device = target_w2cs.device
        pixels, masks = super().render_cache(
            target_w2cs.to(self.weight_dtype).to(self.device),
            target_intrinsics.to(self.weight_dtype).to(self.device),
            render_depth,
        )
        pixels, masks = pixels.to(output_device), masks.to(output_device)

        # Apply noise augmentation (stronger for older buffers)
        if not render_depth and self.noise_aug_strength > 0:
            noise = torch.randn(pixels.shape, generator=self.generator, device=pixels.device, dtype=pixels.dtype)
            per_buffer_noise = (torch.arange(start=pixels.shape[2] - 1, end=-1, step=-1, device=pixels.device) *
                                self.noise_aug_strength)
            pixels = pixels + noise * per_buffer_noise.reshape(1, 1, -1, 1, 1, 1)
        return pixels, masks
