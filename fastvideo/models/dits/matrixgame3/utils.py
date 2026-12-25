from __future__ import annotations

import numpy as np
import torch

from fastvideo.models.dits.lingbotworld.cam_utils import (
    compute_relative_poses,
    get_plucker_embeddings,
    interpolate_camera_poses,
)
from fastvideo.models.dits.matrixgame2.utils import create_action_presets

WSAD_OFFSET = 12.35
DIAGONAL_OFFSET = 8.73
MOUSE_PITCH_SENSITIVITY = 15.0
MOUSE_YAW_SENSITIVITY = 15.0
MOUSE_THRESHOLD = 0.02


def _axis_offset(positive: float, negative: float) -> float:
    if positive > 0.5 and negative < 0.5:
        return WSAD_OFFSET
    if negative > 0.5 and positive < 0.5:
        return -WSAD_OFFSET
    return 0.0


def compute_next_pose_from_action(current_pose, keyboard_action, mouse_action):
    x, y, z, pitch, yaw = current_pose
    w, s, a, d = keyboard_action[:4]
    mouse_x, mouse_y = mouse_action[:2]

    new_pitch = pitch + (MOUSE_PITCH_SENSITIVITY * mouse_x if abs(mouse_x) >= MOUSE_THRESHOLD else 0.0)
    new_yaw = yaw + (MOUSE_YAW_SENSITIVITY * mouse_y if abs(mouse_y) >= MOUSE_THRESHOLD else 0.0)
    new_yaw = (new_yaw + 180) % 360 - 180

    local_forward, local_right = _axis_offset(w, s), _axis_offset(d, a)
    if local_forward and local_right:
        local_forward = np.sign(local_forward) * DIAGONAL_OFFSET
        local_right = np.sign(local_right) * DIAGONAL_OFFSET

    # float() keeps the poses' float32 out of the trigonometry.
    yaw_rad = float(np.deg2rad(float((yaw + new_yaw) / 2.0)))
    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    delta_x = cos_yaw * local_forward - sin_yaw * local_right
    delta_y = sin_yaw * local_forward + cos_yaw * local_right
    return np.array([x + delta_x, y + delta_y, z, new_pitch, new_yaw], dtype=np.float32)


def compute_all_poses_from_actions(keyboard_conditions, mouse_conditions):
    poses = np.zeros((len(keyboard_conditions), 5), dtype=np.float32)
    for idx in range(len(keyboard_conditions) - 1):
        poses[idx + 1] = compute_next_pose_from_action(poses[idx], keyboard_conditions[idx], mouse_conditions[idx])
    return poses


def _focal_lengths(height: int, width: int) -> tuple[float, float]:
    half_fov_tan = float(np.tan(float(np.deg2rad(90.0)) / 2.0))
    return width / (2.0 * half_fov_tan), height / (2.0 * half_fov_tan)


def build_intrinsics(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor([[*_focal_lengths(height, width), width / 2.0, height / 2.0]], device=device, dtype=dtype)


def build_matrixgame3_action_preset(num_frames: int, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    presets = create_action_presets(num_frames=num_frames, keyboard_dim=6, seed=seed)
    return presets["keyboard"], presets["mouse"]


def interpolate_camera_poses_handedness(
    src_indices: np.ndarray,
    src_rot_mat: np.ndarray,
    src_trans_vec: np.ndarray,
    tgt_indices: np.ndarray,
) -> torch.Tensor:
    dets = np.linalg.det(src_rot_mat)
    flip_handedness = dets.size > 0 and np.median(dets) < 0.0
    if flip_handedness:
        flip_mat = np.diag([1.0, 1.0, -1.0]).astype(src_rot_mat.dtype)
        src_rot_mat = src_rot_mat @ flip_mat
    c2ws = interpolate_camera_poses(src_indices=src_indices, src_rot_mat=src_rot_mat, src_trans_vec=src_trans_vec,
                                    tgt_indices=tgt_indices)
    if flip_handedness:
        c2ws[:, :3, :3] = c2ws[:, :3, :3] @ torch.from_numpy(flip_mat).to(c2ws.device, dtype=c2ws.dtype)
    return c2ws


def build_extrinsics_from_actions(keyboard_conditions: torch.Tensor, mouse_conditions: torch.Tensor) -> torch.Tensor:
    keyboard, mouse = (cond.detach().to(dtype=torch.float32).cpu().numpy()
                       for cond in (keyboard_conditions, mouse_conditions))
    poses = compute_all_poses_from_actions(keyboard, mouse)
    rotations = np.concatenate([np.zeros((poses.shape[0], 1), dtype=np.float32), poses[:, 3:5]], axis=1)
    return build_extrinsics(rotations, poses[:, :3])


def build_extrinsics(video_rotation: np.ndarray, video_position: np.ndarray) -> torch.Tensor:
    extrinsics = []
    for frame_rotation, frame_position in zip(video_rotation, video_position, strict=False):
        angles = np.radians(list(frame_rotation))  # roll, pitch, yaw
        cos_r, cos_p, cos_y = (np.cos(angle) for angle in angles)
        sin_r, sin_p, sin_y = (np.sin(angle) for angle in angles)
        rot_z = np.array([[cos_y, -sin_y, 0], [sin_y, cos_y, 0], [0, 0, 1]], dtype=np.float32)
        rot_y = np.array([[cos_p, 0, sin_p], [0, 1, 0], [-sin_p, 0, cos_p]], dtype=np.float32)
        rot_x = np.array([[1, 0, 0], [0, cos_r, -sin_r], [0, sin_r, cos_r]], dtype=np.float32)
        ext = np.eye(4, dtype=np.float32)
        ext[:3, :3] = rot_z @ rot_y @ rot_x
        ext[:3, 3] = np.asarray(frame_position, dtype=np.float32)
        extrinsics.append(ext)

    r_init = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]], dtype=np.float32)
    extrinsics_tensor = torch.from_numpy(np.stack(extrinsics, axis=0)).float()
    extrinsics_tensor[:, :3, :3] = extrinsics_tensor[:, :3, :3] @ torch.from_numpy(r_init)
    extrinsics_tensor[:, :3, 3] = extrinsics_tensor[:, :3, 3] * 0.01
    return extrinsics_tensor


def build_plucker_from_c2ws(
    c2ws_seq: torch.Tensor,
    src_indices: np.ndarray,
    tgt_indices: np.ndarray,
    *,
    target_h: int,
    target_w: int,
    latent_h: int,
    latent_w: int,
    framewise: bool = True,
) -> torch.Tensor:
    c2ws_np = c2ws_seq.detach().to(dtype=torch.float32).cpu().numpy()
    c2ws_infer = interpolate_camera_poses_handedness(src_indices, c2ws_np[:, :3, :3], c2ws_np[:, :3, 3], tgt_indices)
    c2ws_infer = compute_relative_poses(c2ws_infer.to(device=c2ws_seq.device, dtype=c2ws_seq.dtype),
                                        framewise=framewise)
    return build_plucker_from_pose(c2ws_infer, target_h=target_h, target_w=target_w, latent_h=latent_h,
                                   latent_w=latent_w)


def build_plucker_from_pose(
    c2ws_pose: torch.Tensor,
    *,
    target_h: int,
    target_w: int,
    latent_h: int,
    latent_w: int,
) -> torch.Tensor:
    num_frames = c2ws_pose.shape[0]
    ks = build_intrinsics(target_h, target_w, c2ws_pose.device, c2ws_pose.dtype).repeat(num_frames, 1)
    plucker = get_plucker_embeddings(c2ws_pose, ks, target_h, target_w)
    c1, c2 = target_h // latent_h, target_w // latent_w
    plucker = plucker.view(num_frames, latent_h, c1, latent_w, c2, 6)
    plucker = plucker.permute(0, 1, 3, 5, 2, 4).reshape(num_frames, latent_h, latent_w, 6 * c1 * c2)
    return plucker.permute(3, 0, 1, 2).unsqueeze(0)


def select_memory_idx_fov(
    extrinsics_all: torch.Tensor | np.ndarray,
    current_start_frame_idx: int,
    selected_index_base: list[int],
    *,
    height: int = 720,
    width: int = 1280,
    return_confidence: bool = False,
) -> list[int] | tuple[list[int], list[float]]:
    if isinstance(extrinsics_all, np.ndarray):
        extrinsics_all = torch.from_numpy(extrinsics_all)
    extrinsics = extrinsics_all.float()
    if current_start_frame_idx <= 1:
        selected = [0] * len(selected_index_base)
        return (selected, [0.0] * len(selected)) if return_confidence else selected

    device = extrinsics.device
    fx, fy = _focal_lengths(height, width)
    near, far = 0.1, 30.0

    candidate_indices = torch.arange(1, current_start_frame_idx, device=device)
    r_cand_inv = extrinsics[candidate_indices, :3, :3].transpose(1, 2)
    t_cand_inv = -torch.bmm(r_cand_inv, extrinsics[candidate_indices, :3, 3:4])

    # Sample points of the camera frustum.
    num_side = 10
    sides = torch.linspace(-1, 1, num_side, device=device)
    depths = torch.linspace(near, far, num_side, device=device)
    grid_x, grid_y, grid_z = (grid.reshape(-1) for grid in torch.meshgrid(sides, sides, depths, indexing="ij"))
    points_cam_base = torch.stack(
        [grid_x * grid_z * (width / (2 * fx)), grid_y * grid_z * (height / (2 * fy)), grid_z], dim=0)

    selected_index: list[int] = []
    selected_confidence: list[float] = []
    for frame_idx in selected_index_base:
        base_pose = extrinsics[frame_idx]
        points_world = base_pose[:3, :3] @ points_cam_base + base_pose[:3, 3:4]
        points_in_cands = torch.bmm(r_cand_inv, points_world.expand(len(candidate_indices), -1, -1)) + t_cand_inv
        x, y, z = points_in_cands.unbind(1)
        u = (x * fx / torch.clamp(z, min=1e-6)) + width / 2
        v = (y * fy / torch.clamp(z, min=1e-6)) + height / 2
        in_view = (z > near) & (z < far) & (u >= 0) & (u <= width) & (v >= 0) & (v <= height)
        ratios = in_view.float().mean(dim=1)
        best_idx = torch.argmax(ratios)
        selected_index.append(candidate_indices[best_idx].item())
        selected_confidence.append(ratios[best_idx].item())
    return (selected_index, selected_confidence) if return_confidence else selected_index
