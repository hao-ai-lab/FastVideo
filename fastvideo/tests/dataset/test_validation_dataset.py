# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the media paths of ValidationDataset."""
import json
import os

import pytest

from fastvideo.dataset import validation_dataset

URL = "https://example.com/media/sample.mp4"


@pytest.fixture(autouse=True)
def single_process_with_stub_loaders(monkeypatch):
    monkeypatch.setattr(validation_dataset, "get_world_rank", lambda: 0)
    monkeypatch.setattr(validation_dataset, "get_world_size", lambda: 1)
    monkeypatch.setattr(validation_dataset, "get_sp_world_size", lambda: 1)
    monkeypatch.setattr(validation_dataset, "load_image", lambda path: path)
    monkeypatch.setattr(validation_dataset, "load_video", lambda path: path)


def _first_sample(tmp_path, **row):
    filename = tmp_path / "validation.json"
    filename.write_text(json.dumps({"data": [{"caption": "a cat", **row}]}), encoding="utf-8")
    return next(iter(validation_dataset.ValidationDataset(str(filename))))


@pytest.mark.parametrize("path_key, media_key", [
    ("image_path", "image"),
    ("video_path", "video"),
    ("control_image_path", "control_image"),
    ("control_video_path", "control_video"),
])
def test_url_is_loaded_unchanged(tmp_path, path_key, media_key):
    sample = _first_sample(tmp_path, **{path_key: URL})

    assert sample[path_key] == URL
    assert sample[media_key] == URL


def test_relative_path_is_resolved_against_dataset_dir(tmp_path):
    (tmp_path / "cat.png").write_bytes(b"")

    sample = _first_sample(tmp_path, image_path="cat.png")

    assert sample["image_path"] == os.path.join(str(tmp_path), "cat.png")
    assert sample["image"] == sample["image_path"]
