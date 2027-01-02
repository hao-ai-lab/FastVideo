# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import numpy as np
import pytest
import torch

from fastvideo.pipelines.preprocess import (
    preprocess_cosmos25_overfit,
    preprocess_cosmos_overfit,
    preprocess_hunyuan_overfit,
)
from fastvideo.pipelines.preprocess.overfit_utils import load_video


def test_overfit_scripts_share_video_loader():
    assert preprocess_cosmos25_overfit.load_video is load_video
    assert preprocess_cosmos_overfit.load_video is load_video
    assert preprocess_hunyuan_overfit.load_video is load_video


@pytest.mark.parametrize("num_frames, indices", [(1, [0]), (2, [0, 1]), (4, [0, 1, 1, 1])])
def test_load_video_rgb_and_frame_count(tmp_path, num_frames, indices):
    path = str(tmp_path / "clip.mp4")
    first = np.full((2, 3, 3), [0, 64, 255], dtype=np.uint8)
    second = np.full((2, 3, 3), [255, 128, 0], dtype=np.uint8)
    with patch("cv2.VideoCapture") as capture:
        reader = capture.return_value
        reader.read.side_effect = [(True, first), (True, second), (False, None)]
        video = load_video(path, num_frames)

    capture.assert_called_once_with(path)
    reader.release.assert_called_once_with()
    assert reader.read.call_count == min(num_frames, 3)
    assert video.shape == (1, 3, num_frames, 2, 3)
    assert video.dtype == torch.float32
    assert video.device.type == "cpu"
    assert video.min() == -1 and video.max() == 1
    rgb = torch.tensor([[255, 64, 0], [0, 128, 255]], dtype=torch.float32)
    expected = (rgb[indices] / 127.5 - 1).T[None, :, :, None, None]
    torch.testing.assert_close(video, expected.expand_as(video), rtol=0, atol=0)
