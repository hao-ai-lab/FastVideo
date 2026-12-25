from __future__ import annotations

import asyncio
import os
import random

import numpy as np
import torch
from PIL import Image

from fastvideo.distributed.parallel_state import get_local_torch_device
from fastvideo.utils import logger

try:
    import cv2
except ImportError:
    cv2 = None

CAM_VALUE = 0.1
CAMERA_MAP = {"i": [CAM_VALUE, 0], "k": [-CAM_VALUE, 0], "j": [0, -CAM_VALUE], "l": [0, CAM_VALUE], "u": [0, 0]}

# base_distilled_model (universal): W/S/A/D
KEYBOARD_MAP_4 = {"w": [1, 0, 0, 0], "s": [0, 1, 0, 0], "a": [0, 0, 1, 0], "d": [0, 0, 0, 1], "q": [0, 0, 0, 0]}
# gta_distilled_model: W/S only (steering via mouse)
KEYBOARD_MAP_2 = {"w": [1, 0], "s": [0, 1], "q": [0, 0]}
KEYBOARD_MAP_7 = {  # templerun_distilled_model: still/w/s/left/right/a/d
    "q": [1, 0, 0, 0, 0, 0, 0],  # still
    "w": [0, 1, 0, 0, 0, 0, 0],  # forward
    "s": [0, 0, 1, 0, 0, 0, 0],  # back
    "j": [0, 0, 0, 1, 0, 0, 0],  # left (swipe)
    "l": [0, 0, 0, 0, 1, 0, 0],  # right (swipe)
    "a": [0, 0, 0, 0, 0, 1, 0],  # a
    "d": [0, 0, 0, 0, 0, 0, 1],  # d
}
KEYBOARD_MAP = KEYBOARD_MAP_4  # Default for backward compatibility
SOLARIS_MOVEMENT_KEY_INDICES = {"W": 11, "S": 12, "A": 13, "D": 14}


def retain_kv_with_sink(
    k: torch.Tensor,
    v: torch.Tensor,
    target_len: int,
    sink_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k.shape[1] <= target_len or sink_size <= 0:
        return k[:, -target_len:], v[:, -target_len:]

    sink_len = min(int(sink_size), target_len, k.shape[1])
    tail_len = target_len - sink_len
    if tail_len <= 0:
        return k[:, :sink_len], v[:, :sink_len]
    return (torch.cat([k[:, :sink_len], k[:, sink_len:][:, -tail_len:]], dim=1),
            torch.cat([v[:, :sink_len], v[:, sink_len:][:, -tail_len:]], dim=1))


def _require_cv2() -> bool:
    if cv2 is None:
        logger.warning("OpenCV is not available; skipping MatrixGame2 validation overlay.")
        return False
    return True


def _matrixgame2_overlay_keys_from_keyboard(keyboard_frame: np.ndarray | torch.Tensor) -> dict[str, bool]:
    vec = np.asarray(keyboard_frame, dtype=np.float32).reshape(-1)
    dim = vec.shape[0]
    if dim >= 23:
        indices = SOLARIS_MOVEMENT_KEY_INDICES
    elif dim == 7:
        indices = {"W": 1, "S": 2, "A": 5, "D": 6}
    elif dim >= 6 or dim == 4:
        indices = {"W": 0, "S": 1, "A": 2, "D": 3}
    elif dim == 2:
        indices = {"W": 0, "S": 1}
    else:
        indices = {}
    pressed = {"W": False, "S": False, "A": False, "D": False}
    pressed.update({key: bool(vec[idx] > 0.5) for key, idx in indices.items()})
    return pressed


def draw_rounded_rectangle(
    image: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    radius: int = 10,
    alpha: float = 0.5,
) -> None:
    if not _require_cv2():
        return

    overlay = image.copy()
    x1, y1 = top_left
    x2, y2 = bottom_right
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    left, right, top, bottom = x1 + radius, x2 - radius, y1 + radius, y2 - radius
    for center, angle in (((left, top), 180), ((right, top), 270), ((left, bottom), 90), ((right, bottom), 0)):
        cv2.ellipse(overlay, center, (radius, radius), angle, 0, 90, color, -1)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def draw_keys_on_frame(
    frame: np.ndarray,
    keys: dict[str, bool],
    key_size: tuple[int, int] = (30, 30),
    top_margin: int = 15,
) -> None:
    if not _require_cv2():
        return

    key_w, key_h = key_size
    left_margin, gap = 15, 3
    second_row = top_margin + key_h + gap
    key_positions = {
        "W": (left_margin + key_w + gap, top_margin),
        "A": (left_margin, second_row),
        "S": (left_margin + key_w + gap, second_row),
        "D": (left_margin + (key_w + gap) * 2, second_row),
    }
    for key, (x, y) in key_positions.items():
        color, alpha = ((0, 255, 0), 0.8) if keys.get(key, False) else ((200, 200, 200), 0.5)
        draw_rounded_rectangle(frame, (x, y), (x + key_w, y + key_h), color, radius=5, alpha=alpha)
        text_w, text_h = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        text_origin = (x + (key_w - text_w) // 2, y + (key_h + text_h) // 2)
        cv2.putText(frame, key, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def draw_mouse_on_frame(frame: np.ndarray, yaw: float, pitch: float, top_margin: int = 15) -> None:
    if not _require_cv2():
        return

    _, width, _ = frame.shape
    right_margin, radius = 15, 25
    center_x, center_y = width - right_margin - radius, top_margin + radius
    max_arrow = radius - 5
    dx = max(-max_arrow, min(max_arrow, int(yaw * radius * 8)))
    dy = max(-max_arrow, min(max_arrow, int(-pitch * radius * 8)))

    center, grey = (center_x, center_y), (100, 100, 100)
    cv2.circle(frame, center, radius, (50, 50, 50), -1)
    cv2.circle(frame, center, radius, (200, 200, 200), 1)
    cv2.line(frame, (center_x - max_arrow, center_y), (center_x + max_arrow, center_y), grey, 1)
    cv2.line(frame, (center_x, center_y - max_arrow), (center_x, center_y + max_arrow), grey, 1)
    if abs(dx) > 1 or abs(dy) > 1:
        cv2.arrowedLine(frame, center, (center_x + dx, center_y + dy), (0, 255, 0), 2, tipLength=0.3)


def _to_action_array(cond: np.ndarray | torch.Tensor | None) -> np.ndarray | None:
    if cond is None:
        return None
    if torch.is_tensor(cond):
        cond = cond.detach().cpu().float().numpy()
    cond = np.asarray(cond, dtype=np.float32)
    return cond[0] if cond.ndim == 3 and cond.shape[0] == 1 else cond


def overlay_validation_actions_on_frames(
    frames: list[np.ndarray],
    keyboard_cond: np.ndarray | torch.Tensor | None = None,
    mouse_cond: np.ndarray | torch.Tensor | None = None,
) -> list[np.ndarray]:
    if (keyboard_cond is None and mouse_cond is None) or not _require_cv2():
        return frames

    keyboard, mouse = _to_action_array(keyboard_cond), _to_action_array(mouse_cond)
    processed_frames: list[np.ndarray] = []
    for frame_idx, frame in enumerate(frames):
        frame = np.ascontiguousarray(frame.copy())
        if keyboard is not None and frame_idx < len(keyboard):
            draw_keys_on_frame(frame, _matrixgame2_overlay_keys_from_keyboard(keyboard[frame_idx]))
        if mouse is not None and frame_idx < len(mouse):
            # MG action convention: mouse[0]=pitch, mouse[1]=yaw.
            draw_mouse_on_frame(frame, yaw=float(mouse[frame_idx, 1]), pitch=float(mouse[frame_idx, 0]))
        processed_frames.append(frame)
    return processed_frames


def scale_keyboard_condition(keyboard_condition: torch.Tensor, scale: float) -> torch.Tensor:
    return keyboard_condition if float(scale) == 1.0 else keyboard_condition * float(scale)


def expand_action_to_frames(action: dict, num_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
    # [D] -> [1, num_frames, D]
    result = {
        key: None if tensor is None else tensor.unsqueeze(0).repeat(num_frames, 1).unsqueeze(0)
        for key, tensor in action.items()
    }
    if result.get("mouse") is None:
        keyboard = result.get("keyboard")
        device = get_local_torch_device() if keyboard is None else keyboard.device
        result["mouse"] = torch.zeros(1, num_frames, 2, device=device)
    return result["keyboard"], result["mouse"]


def _log_controls(*lines: str) -> None:
    for line in ("", "-" * 30, *lines, "-" * 30):
        logger.info(line)


def get_current_action(mode="universal"):
    movement_help = "PRESS [W, S, A, D, Q] FOR MOVEMENT\n (W: forward, S: back, A: left, D: right, Q: no move)"
    if mode == "universal":
        _log_controls("PRESS [I, K, J, L, U] FOR CAMERA TRANSFORM\n (I: up, K: down, J: left, L: right, U: no move)",
                      movement_help)
        while True:
            try:
                idx_mouse = input("Please input the mouse action (e.g. `U`):\n").strip().lower()
                idx_keyboard = input("Please input the keyboard action (e.g. `W`):\n").strip().lower()
                if idx_mouse in CAMERA_MAP and idx_keyboard in KEYBOARD_MAP_4:
                    break
            except Exception:
                pass
        mouse_cond, keyboard_cond = CAMERA_MAP[idx_mouse], KEYBOARD_MAP_4[idx_keyboard]
    elif mode == "gta_drive":
        _log_controls(movement_help)
        steering = {"a": [0, -CAM_VALUE], "d": [0, CAM_VALUE], "q": [0, 0]}
        while True:
            try:
                keys = input("Please input the actions (split with ` `):\n"
                             "(e.g. `W` for forward, `W A` for forward and left)\n").strip().lower().split(" ")
                # `q` counts as steering only, so `q w` is a valid pair.
                idx_mouse = [key for key in keys if key in steering] or ["q"]
                idx_keyboard = [key for key in keys if key in KEYBOARD_MAP_2 and key not in steering] or ["q"]
                if len(idx_mouse) == len(idx_keyboard) == 1:
                    break
            except Exception:
                pass
        mouse_cond, keyboard_cond = steering[idx_mouse[0]], KEYBOARD_MAP_2[idx_keyboard[0]]
    elif mode == "templerun":
        _log_controls("PRESS [W, S, A, D, Z, C, Q] FOR ACTIONS\n (W: jump, S: slide, A: left side, D: right side, "
                      "Z: turn left, C: turn right, Q: no move)")
        actions = {key: KEYBOARD_MAP_7[key] for key in "wsadq"}
        actions.update(z=KEYBOARD_MAP_7["j"], c=KEYBOARD_MAP_7["l"])
        while True:
            try:
                idx_keyboard = input("Please input the action: \n"
                                     "(e.g. `W` for forward, `Z` for turning left)\n").strip().lower()
                if idx_keyboard in actions:
                    break
            except Exception:
                pass
        return {"keyboard": torch.tensor(actions[idx_keyboard]).cuda()}
    return {"mouse": torch.tensor(mouse_cond).cuda(), "keyboard": torch.tensor(keyboard_cond).cuda()}


async def get_current_action_async(mode="universal"):
    return await asyncio.to_thread(get_current_action, mode)


def load_initial_image(image_path: str = None) -> Image.Image:
    if image_path and os.path.exists(image_path):
        return Image.open(image_path).convert("RGB")
    logger.warning("No image provided, creating placeholder...")
    return Image.new("RGB", (640, 352), (128, 128, 128))


# keyboard_dim -> (single actions, double actions, cameras, keyboard column of each action)
_ACTION_PRESETS = {
    # GTA model: W, S only (steering via mouse)
    2: (["forward", "back"], [], ["camera_l", "camera_r"], {"forward": 0, "back": 1}),
    # Universal model: W, S, A, D
    4: (["forward", "left", "right"], ["forward_left", "forward_right"], ["camera_l", "camera_r"],
        {"forward": 0, "back": 1, "left": 2, "right": 3}),
    6: (["forward", "back", "left", "right"], ["forward_left", "forward_right"], ["camera_l", "camera_r"],
        {"forward": 0, "back": 1, "left": 2, "right": 3, "t1": 4, "t2": 5}),
    # Temple Run model: still, w, s, left, right, a, d (no mouse)
    7: (["forward", "back", "left", "right"], [], [],
        {"still": 0, "forward": 1, "back": 2, "left": 3, "right": 4, "a": 5, "d": 6}),
}


def create_action_presets(num_frames: int, keyboard_dim: int = 4, seed: int = None):
    if keyboard_dim not in _ACTION_PRESETS:
        raise ValueError(f"keyboard_dim must be 2, 4, 6, or 7, got {keyboard_dim}")
    if num_frames % 4 != 1:
        raise ValueError("Matrix-Game conditioning expects num_frames to be 4k+1.")
    if seed is not None:
        random.seed(seed)

    singles, doubles, cameras, keyboard_idx = _ACTION_PRESETS[keyboard_dim]
    names = doubles * 5 + cameras * 5 + singles * 5
    names += [f"{action}_{camera}" for action in singles + doubles for camera in cameras]

    camera_values = {"camera_l": [0, -CAM_VALUE], "camera_r": [0, CAM_VALUE]}
    data = []
    for name in names:
        keyboard, mouse = torch.zeros((4, keyboard_dim)), torch.zeros((4, 2))
        for camera in cameras:
            if camera in name:
                mouse[:] = torch.tensor(camera_values[camera])
        for action in singles:
            if action in name:
                keyboard[:, keyboard_idx[action]] = 1
        data.append((keyboard, mouse))

    keyboard_condition = torch.zeros((num_frames, keyboard_dim))
    mouse_condition = torch.zeros((num_frames, 2))
    current_frame = 0
    selections = [12]
    while current_frame < num_frames:
        # Both draws happen every step, so a seed keeps giving the same sequence.
        rd_frame = selections[random.randint(0, len(selections) - 1)]
        key_seq, mouse_seq = data[random.randint(0, len(data) - 1)]
        if current_frame == 0:
            keyboard_condition[:1], mouse_condition[:1] = key_seq[:1], mouse_seq[:1]
            current_frame = 1
        else:
            end = min(current_frame + rd_frame, num_frames)
            repeats = (end - current_frame) // 4
            keyboard_condition[current_frame:end] = key_seq.repeat(repeats, 1)
            mouse_condition[current_frame:end] = mouse_seq.repeat(repeats, 1)
            current_frame = end
    return {"keyboard": keyboard_condition, "mouse": mouse_condition}


def parse_config(config, mode="universal"):
    assert mode in ['universal', 'gta_drive', 'templerun']
    key_data, mouse_data = {}, {}
    key, mouse = (config, None) if mode == 'templerun' else config
    for i in range(len(key)):
        if mode == 'templerun':
            _, w, s, left, right, a, d = key[i]
        elif mode == 'universal':
            w, s, a, d = key[i]
        else:
            w, s, a, d = key[i][0], key[i][1], mouse[i][1] < 0, mouse[i][1] > 0
        key_data[i] = {"W": bool(w), "A": bool(a), "S": bool(s), "D": bool(d)}
        if mode == 'templerun':
            key_data[i].update({"left": bool(left), "right": bool(right)})
        elif mode == 'universal':
            mouse_y, mouse_x = mouse[i]
            if i == 0:
                mouse_data[i] = (320, 352 // 2)
            else:
                prev_x, prev_y = mouse_data[i - 1]
                mouse_data[i] = (prev_x + mouse_x * 1.5, prev_y - mouse_y * 6.0)
    return key_data, mouse_data
