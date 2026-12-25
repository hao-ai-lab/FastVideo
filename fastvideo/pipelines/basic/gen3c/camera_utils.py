# SPDX-License-Identifier: Apache-2.0
# Ported from NVIDIA GEN3C: cosmos_predict1/diffusion/inference/camera_utils.py
"""Camera trajectory generation utilities for GEN3C 3D cache conditioning."""

import math

import torch

_AXIS_MAP = {
    "left": (False, "x"),
    "right": (True, "x"),
    "up": (False, "y"),
    "down": (True, "y"),
    "zoom_in": (True, "z"),
    "zoom_out": (False, "z"),
}


def apply_transformation(Bx4x4: torch.Tensor, another_matrix: torch.Tensor) -> torch.Tensor:
    """Apply batch transformation to a matrix."""
    if another_matrix.dim() == 2:
        another_matrix = another_matrix.unsqueeze(0).expand(Bx4x4.shape[0], -1, -1)
    return torch.bmm(Bx4x4, another_matrix)


def look_at_matrix(camera_pos: torch.Tensor, target: torch.Tensor, invert_pos: bool = True) -> torch.Tensor:
    """Create a 4x4 look-at view matrix pointing camera toward target."""
    forward = (target - camera_pos).float()
    forward = forward / torch.norm(forward)
    up = torch.tensor([0.0, 1.0, 0.0], device=camera_pos.device)
    right = torch.cross(up, forward)
    right = right / torch.norm(right)

    look_at = torch.eye(4, device=camera_pos.device)
    look_at[0, :3] = right
    look_at[1, :3] = torch.cross(forward, right)
    look_at[2, :3] = forward
    look_at[:3, 3] = (-camera_pos) if invert_pos else camera_pos
    return look_at


def _views_along(
    positions: list[torch.Tensor],
    world_to_camera_matrix: torch.Tensor,
    look_at_target: torch.Tensor,
    initial_camera_pos: torch.Tensor,
    camera_rotation: str,
) -> torch.Tensor:
    """Look-at view matrix for every camera position, composed with the initial world-to-camera matrix."""
    trajectory = []
    for pos in positions:
        if camera_rotation == "center_facing":
            target = look_at_target
        elif camera_rotation == "trajectory_aligned":
            target = look_at_target + pos * 2
        elif camera_rotation == "no_rotation":
            target = look_at_target + pos
        else:
            raise ValueError(f"camera_rotation should be center_facing, trajectory_aligned, "
                             f"or no_rotation, got {camera_rotation}")
        trajectory.append(look_at_matrix(initial_camera_pos + pos, target))
    return apply_transformation(torch.stack(trajectory), world_to_camera_matrix)


def create_horizontal_trajectory(
    world_to_camera_matrix: torch.Tensor,
    center_depth: float,
    positive: bool = True,
    n_steps: int = 13,
    distance: float = 0.1,
    device: str = "cuda",
    axis: str = "x",
    camera_rotation: str = "center_facing",
) -> torch.Tensor:
    """Create a linear camera trajectory along a specified axis."""
    look_at_target = torch.tensor([0.0, 0.0, center_depth]).to(device)
    initial_camera_pos = torch.tensor([0, 0, 0], device=device, dtype=torch.float32)
    positions = []
    for i in range(n_steps):
        offset = i * distance * center_depth / n_steps * (1 if positive else -1)
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Axis should be x, y or z, got {axis}")
        positions.append(torch.tensor([offset if axis == name else 0 for name in "xyz"], device=device))
    return _views_along(positions, world_to_camera_matrix, look_at_target, initial_camera_pos, camera_rotation)


def create_spiral_trajectory(
    world_to_camera_matrix: torch.Tensor,
    center_depth: float,
    radius_x: float = 0.03,
    radius_y: float = 0.02,
    radius_z: float = 0.0,
    positive: bool = True,
    camera_rotation: str = "center_facing",
    n_steps: int = 13,
    device: str = "cuda",
    start_from_zero: bool = True,
    num_circles: int = 1,
) -> torch.Tensor:
    """Create a spiral/circular camera trajectory."""
    look_at_target = torch.tensor([0.0, 0.0, center_depth]).to(device)
    initial_camera_pos = torch.tensor([0, 0, 0], device=device, dtype=torch.float32)
    theta_max = 2 * math.pi * num_circles
    positions = []
    for i in range(n_steps):
        theta = theta_max * i / (n_steps - 1)
        if start_from_zero:
            x = radius_x * (math.cos(theta) - 1) * (1 if positive else -1) * center_depth
        else:
            x = radius_x * math.cos(theta) * center_depth
        y = radius_y * math.sin(theta) * center_depth
        z = radius_z * math.sin(theta) * center_depth
        positions.append(torch.tensor([x, y, z], device=device))
    return _views_along(positions, world_to_camera_matrix, look_at_target, initial_camera_pos, camera_rotation)


def generate_camera_trajectory(
    trajectory_type: str,
    initial_w2c: torch.Tensor,
    initial_intrinsics: torch.Tensor,
    num_frames: int,
    movement_distance: float,
    camera_rotation: str = "center_facing",
    center_depth: float = 1.0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a GEN3C camera trajectory from one (4, 4) world-to-camera and one (3, 3) intrinsics matrix.

    ``trajectory_type`` is "left", "right", "up", "down", "zoom_in", "zoom_out", "clockwise",
    "counterclockwise" or "none" (static camera).

    Returns (1, num_frames, 4, 4) world-to-camera matrices and (1, num_frames, 3, 3) intrinsics.
    """
    if trajectory_type in ("clockwise", "counterclockwise"):
        w2cs = create_spiral_trajectory(
            world_to_camera_matrix=initial_w2c,
            center_depth=center_depth,
            n_steps=num_frames,
            positive=trajectory_type == "clockwise",
            device=device,
            camera_rotation=camera_rotation,
            radius_x=movement_distance,
            radius_y=movement_distance,
        )
    elif trajectory_type == "none":
        w2cs = initial_w2c.unsqueeze(0).expand(num_frames, -1, -1)
    elif trajectory_type in _AXIS_MAP:
        positive, axis = _AXIS_MAP[trajectory_type]
        w2cs = create_horizontal_trajectory(
            world_to_camera_matrix=initial_w2c,
            center_depth=center_depth,
            n_steps=num_frames,
            positive=positive,
            axis=axis,
            distance=movement_distance,
            device=device,
            camera_rotation=camera_rotation,
        )
    else:
        raise ValueError(f"Unsupported trajectory type: {trajectory_type}")

    if initial_intrinsics.dim() == 2:
        intrinsics = initial_intrinsics.unsqueeze(0).unsqueeze(0).repeat(1, num_frames, 1, 1)
    else:
        intrinsics = initial_intrinsics.unsqueeze(0)
    return w2cs.unsqueeze(0), intrinsics
