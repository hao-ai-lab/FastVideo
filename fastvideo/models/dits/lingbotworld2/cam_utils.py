# SPDX-License-Identifier: Apache-2.0
import numpy as np
import os
import torch

# The other official helpers are identical to LingBot World 1; only `get_plucker_embeddings` differs.
from fastvideo.models.dits.lingbotworld.cam_utils import (  # noqa: F401
    SE3_inverse,
    compute_relative_poses,
    create_meshgrid,
    get_Ks_transformed,
    interpolate_camera_poses,
)

# --- Official Code (Leave Unchanged) ---


def get_plucker_embeddings(
    c2ws_mat: torch.Tensor,
    Ks: torch.Tensor,
    height: int,
    width: int,
):
    n_frames = c2ws_mat.shape[0]
    device = c2ws_mat.device
    dtype = c2ws_mat.dtype

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype) + 0.5,
        torch.arange(width, device=device, dtype=dtype) + 0.5,
        indexing='ij',
    )
    x_flat = grid_x.reshape(-1)
    y_flat = grid_y.reshape(-1)

    fx, fy, cx, cy = Ks[0, 0], Ks[0, 1], Ks[0, 2], Ks[0, 3]
    dirs = torch.stack([
        (x_flat - cx) / fx,
        (y_flat - cy) / fy,
        torch.ones_like(x_flat),
    ], dim=-1)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)

    rays_d = (c2ws_mat[:, :3, :3] @ dirs.T).transpose(1, 2)
    rays_o = c2ws_mat[:, :3, 3].unsqueeze(1).expand_as(rays_d)
    plucker_embeddings = torch.cat([rays_o, rays_d], dim=-1)
    return plucker_embeddings.view(n_frames, height, width, 6)


# --- Custom ---


def prepare_camera_embedding(
    action_path: str,
    num_frames: int,
    height: int,
    width: int,
    spatial_scale: int = 8,
) -> tuple[torch.Tensor, int]:
    c2ws = np.load(os.path.join(action_path, "poses.npy"))
    num_frames = min(num_frames, ((len(c2ws) - 1) // 4) * 4 + 1)
    c2ws = c2ws[:num_frames]

    Ks = torch.from_numpy(np.load(os.path.join(action_path, "intrinsics.npy"))).float()
    Ks = get_Ks_transformed(
        Ks,
        height_org=480,
        width_org=832,
        height_resize=height,
        width_resize=width,
        height_final=height,
        width_final=width,
    )[0]  # use first frame

    len_c2ws = len(c2ws)
    num_latent_frames = (len_c2ws - 1) // 4 + 1
    c2ws_infer = interpolate_camera_poses(
        src_indices=np.linspace(0, len_c2ws - 1, len_c2ws),
        src_rot_mat=c2ws[:, :3, :3],
        src_trans_vec=c2ws[:, :3, 3],
        tgt_indices=np.linspace(0, len_c2ws - 1, num_latent_frames),
    )
    c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
    plucker = get_plucker_embeddings(c2ws_infer, Ks.repeat(num_latent_frames, 1), height, width)  # [F, H, W, 6]

    # Fold each spatial_scale x spatial_scale pixel block into channels: [1, 6 * scale^2, F, H, W]
    latent_height, latent_width = height // spatial_scale, width // spatial_scale
    plucker = plucker.view(num_latent_frames, latent_height, spatial_scale, latent_width, spatial_scale, 6)
    plucker = plucker.permute(0, 1, 3, 5, 2, 4).contiguous()
    plucker = plucker.view(num_latent_frames, latent_height, latent_width, 6 * spatial_scale * spatial_scale)
    return plucker.permute(3, 0, 1, 2).contiguous().unsqueeze(0), num_frames
