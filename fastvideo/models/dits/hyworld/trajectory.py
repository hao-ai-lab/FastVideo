# HY-WorldPlay/hyvideo/generate_custom_trajectory.py

import json

import numpy as np


def rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def generate_camera_trajectory_local(motions):
    """
    motions: list of dict
             {"forward": 1.0}, {"yaw": np.pi/2}, {"pitch": np.pi/6}, {"right": 1.0}
             - forward: Translation (Forward or Backward)
             - yaw:   Rotate (Left or Right)
             - pitch: Rotate (Up or Down)
             - right: Translation (Right or Left)
             - third_yaw: Third Perspective Rotate (Left or Right)
    """
    T = np.eye(4)
    poses = [T.copy()]

    for move in motions:
        if "yaw" in move:
            T[:3, :3] = T[:3, :3] @ rot_y(move["yaw"])
        if "pitch" in move:
            T[:3, :3] = T[:3, :3] @ rot_x(move["pitch"])

        # Translations are in the camera's local coordinate system
        forward = move.get("forward", 0.0)
        if forward != 0:
            T[:3, 3] += T[:3, :3] @ np.array([0, 0, forward])
        right = move.get("right", 0.0)
        if right != 0:
            T[:3, 3] += T[:3, :3] @ np.array([right, 0, 0])

        # Orbit around the Y-axis through the point one unit ahead of the camera
        third_yaw = move.get("third_yaw", 0.0)
        if third_yaw != 0:
            orbit = np.eye(4)
            orbit[:3, :3] = rot_y(-third_yaw)
            orbit[:3, 3] = np.array([0, 0, 1]) - orbit[:3, 2]
            T = T @ orbit

        poses.append(T.copy())

    return poses


if __name__ == "__main__":
    # Examples: Forward 0.08 * 15 -> Right Rotate 3 degree * 16
    motions = [{"forward": 0.08}] * 15 + [{"yaw": np.deg2rad(3)}] * 16

    intrinsic = [
        [969.6969696969696, 0.0, 960.0],
        [0.0, 969.6969696969696, 540.0],
        [0.0, 0.0, 1.0],
    ]
    custom_c2w = {
        str(i): {
            "extrinsic": pose.tolist(),
            "K": intrinsic
        }
        for i, pose in enumerate(generate_camera_trajectory_local(motions))
    }
    with open("./assets/pose/pose.json", "w") as f:
        json.dump(custom_c2w, f, indent=4, ensure_ascii=False)
