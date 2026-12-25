# SPDX-License-Identifier: Apache-2.0
import io
import os
import tempfile
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote, urlparse

import imageio
import numpy as np
import PIL.Image
import PIL.ImageOps
import requests
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from fastvideo.logger import init_logger

logger = init_logger(__name__)

_RESAMPLING = getattr(PIL.Image, "Resampling", PIL.Image)  # the enum exists since Pillow 9.1.0
PIL_INTERPOLATION = {
    "linear": _RESAMPLING.BILINEAR,
    "bilinear": _RESAMPLING.BILINEAR,
    "bicubic": _RESAMPLING.BICUBIC,
    "lanczos": _RESAMPLING.LANCZOS,
    "nearest": _RESAMPLING.NEAREST,
}


def pil_to_numpy(images: list[PIL.Image.Image] | PIL.Image.Image) -> np.ndarray:
    if not isinstance(images, list):
        images = [images]
    return np.stack([np.array(image).astype(np.float32) / 255.0 for image in images], axis=0)


def numpy_to_pt(images: np.ndarray) -> torch.Tensor:
    arr = images[..., None] if images.ndim == 3 else images
    return torch.from_numpy(arr.transpose(0, 3, 1, 2))


def normalize(images: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return 2.0 * images - 1.0


def _fetch_image_bytes(url: str, attempts: int = 3, timeout: float = 30.0) -> bytes:
    """Download ``url`` fully, retrying transient network errors.

    Reading the whole body makes a connection dropped midway (e.g. an HF-CDN ``IncompleteRead``) fail here, where it
    can be retried, instead of surfacing as a truncated image inside PIL.
    """
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.content
        except requests.RequestException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            # Permanent client errors (4xx except 408/429) won't heal on retry — fail fast.
            permanent = status is not None and 400 <= status < 500 and status not in (408, 429)
            if permanent or attempt == attempts - 1:
                raise
            backoff = 2**attempt
            logger.warning("Failed to download image %s (attempt %d/%d): %s. "
                           "Retrying in %ds.", url, attempt + 1, attempts, e, backoff)
            time.sleep(backoff)
    raise AssertionError("unreachable")


# adapted from diffusers.utils import load_image
def load_image(
    image: str | PIL.Image.Image,
    convert_method: Callable[[PIL.Image.Image], PIL.Image.Image] | None = None,
    exif_transpose: bool = True,
) -> PIL.Image.Image:
    """`exif_transpose=False` keeps the stored pixels instead of rotating by the EXIF orientation tag."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://")):
            img = PIL.Image.open(io.BytesIO(_fetch_image_bytes(image)))
        elif os.path.isfile(image):
            img = PIL.Image.open(image)
        else:
            raise ValueError(
                f"Incorrect path or URL. URLs must start with `http://` or `https://`, and {image} is not a valid path."
            )
    elif isinstance(image, PIL.Image.Image):
        img = image
    else:
        raise ValueError(
            "Incorrect format used for the image. Should be a URL linking to an image, a local path, or a PIL image."
        )
    if exif_transpose:
        img = PIL.ImageOps.exif_transpose(img)
    return convert_method(img) if convert_method is not None else img.convert("RGB")


def _load_gif(gif_path: str) -> tuple[list[PIL.Image.Image], float | None]:
    pil_images = []
    original_fps = None
    with PIL.Image.open(gif_path) as gif:
        if "duration" in gif.info and gif.info["duration"] > 0:
            original_fps = 1000.0 / gif.info["duration"]
        try:
            while True:
                pil_images.append(gif.copy())
                gif.seek(gif.tell() + 1)
        except EOFError:
            pass
    return pil_images, original_fps


def _load_video_with_ffmpeg(video_path: str) -> tuple[list[PIL.Image.Image], float | None]:
    try:
        imageio.plugins.ffmpeg.get_exe()
    except AttributeError as exc:
        raise AttributeError(
            "Unable to find an ffmpeg installation on your machine. Please install via `uv pip install imageio-ffmpeg`"
        ) from exc
    with imageio.get_reader(video_path) as reader:
        meta = reader.get_meta_data()
        fps = meta.get("fps")
        if fps is None and isinstance(meta.get("source_size"), dict):  # format-specific metadata
            fps = meta["source_size"].get("fps")
        frames = [PIL.Image.fromarray(frame) for frame in reader]
    return frames, fps


# adapted from diffusers.utils import load_video
def load_video(
    video: str,
    convert_method: Callable[[list[PIL.Image.Image]], list[PIL.Image.Image]] | None = None,
    return_fps: bool = False,
) -> tuple[list[PIL.Image.Image], float | Any] | list[PIL.Image.Image]:
    is_url = video.startswith(("http://", "https://"))
    if not (is_url or os.path.isfile(video)):
        raise ValueError(
            f"Incorrect path or URL. URLs must start with `http://` or `https://`, and {video} is not a valid path."
        )

    video_path = video
    if is_url:
        response = requests.get(video, stream=True)
        if response.status_code != 200:
            raise ValueError(f"Failed to download video. Status code: {response.status_code}")
        suffix = os.path.splitext(os.path.basename(unquote(urlparse(video).path)))[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            video_path = temp_file.name
            for chunk in response.iter_content(chunk_size=8192):
                temp_file.write(chunk)

    try:
        loader = _load_gif if video_path.endswith(".gif") else _load_video_with_ffmpeg
        frames, fps = loader(video_path)
    finally:
        if is_url and os.path.exists(video_path):
            os.remove(video_path)

    if convert_method is not None:
        frames = convert_method(frames)
    return (frames, fps) if return_fps else frames


def get_default_height_width(
    image: PIL.Image.Image | np.ndarray | torch.Tensor,
    vae_scale_factor: int,
    height: int | None = None,
    width: int | None = None,
) -> tuple[int, int]:
    # Only look at the image for a size that was not given. Tensors are [B, C, H, W], arrays [B, H, W(, C)].
    is_pil, h_dim = isinstance(image, PIL.Image.Image), 2 if isinstance(image, torch.Tensor) else 1
    if height is None:
        height = image.height if is_pil else image.shape[h_dim]
    if width is None:
        width = image.width if is_pil else image.shape[h_dim + 1]
    return height - height % vae_scale_factor, width - width % vae_scale_factor


def resize(
    image: PIL.Image.Image | np.ndarray | torch.Tensor,
    height: int,
    width: int,
    resize_mode: str = "default",
    resample: str = "lanczos",
) -> PIL.Image.Image | np.ndarray | torch.Tensor:
    if resize_mode != "default" and not isinstance(image, PIL.Image.Image):
        raise ValueError(f"Only PIL image input is supported for resize_mode {resize_mode}")
    assert isinstance(image, PIL.Image.Image)
    if resize_mode == "default":
        return image.resize((width, height), resample=PIL_INTERPOLATION[resample])
    if resize_mode == "crop":  # keep the aspect ratio and crop the excess around the center
        src_w, src_h = image.size
        target_ratio = height / width
        if src_h / src_w > target_ratio:
            crop_w, crop_h = src_w, int(src_w * target_ratio)
        else:
            crop_w, crop_h = int(src_h / target_ratio), src_h
        top = max(0, (src_h - crop_h) // 2)
        left = max(0, (src_w - crop_w) // 2)
        image = image.crop((left, top, left + crop_w, top + crop_h))
        return image.resize((width, height), resample=PIL_INTERPOLATION[resample])
    raise ValueError(f"resize_mode {resize_mode} is not supported")


def create_default_image(
    width: int = 512,
    height: int = 512,
    color: tuple[int, int, int] = (0, 0, 0),
) -> PIL.Image.Image:
    return PIL.Image.new("RGB", (width, height), color=color)


def preprocess_reference_image_for_clip(image: PIL.Image.Image, device: torch.device) -> PIL.Image.Image:
    # CLIP expects 224x224
    t = TF.to_tensor(image).sub_(0.5).div_(0.5).to(device)
    t = F.interpolate(t.unsqueeze(0), size=(224, 224), mode="bicubic", align_corners=False).squeeze(0)
    return TF.to_pil_image(t.mul_(0.5).add_(0.5))
