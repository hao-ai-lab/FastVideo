# SPDX-License-Identifier: Apache-2.0
"""Exact cross-request storage for the Open-H3-Regenerate-2K draft-latent encode.

The latent preparation stage encodes a 768p draft video with the fp32 H3 video VAE before upscaling. On the Spark the
compiled encode is still ~82 s of the warm request (~26% of the end-to-end wall), and it is a pure function of the
draft pixels, the encoder tiling, the fixed posterior seed and the model bundle.

This module stores the *normalized native latent* returned by ``_encode_draft``, keyed by a digest of the input file
and encode settings. Off by default. ``FASTVIDEO_H3_DRAFT_LATENT_CACHE=memory`` keeps an in-process LRU; a directory
also persists entries across processes. The cached tensor is the encoder's own output, so this is an exact-tier
optimization. The product path (a native latent supplied by the draft server) never reaches this cache.
"""

from __future__ import annotations

import hashlib
import os

import torch

import fastvideo.envs as envs
from fastvideo.logger import init_logger
from fastvideo.pipelines.basic.minimax_h3.prompt_embeds_cache import DiskBackedTensorCache

logger = init_logger(__name__)

FORMAT = 1

# Content digests are memoized per (absolute path, size, mtime_ns) so the same
# draft file is hashed at most once per process.
_FILE_DIGESTS: dict[tuple[str, int, int], str] = {}


def _file_digest(path: str) -> str:
    absolute = os.path.realpath(path)
    stat = os.stat(absolute)
    memo_key = (absolute, int(stat.st_size), int(stat.st_mtime_ns))
    if memo_key not in _FILE_DIGESTS:
        hasher = hashlib.blake2b(digest_size=16)
        with open(absolute, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(chunk)
        _FILE_DIGESTS[memo_key] = hasher.hexdigest()
    return _FILE_DIGESTS[memo_key]


def draft_latent_cache_key(video_path: str | None, draft_size: object, tile_spec: object, model_path: object,
                           seed: int) -> str | None:
    """Stable digest of everything ``_encode_draft`` consumes."""
    if not video_path or not os.path.isfile(video_path):
        return None
    try:
        digest = _file_digest(video_path)
    except OSError:
        return None
    parts = ("h3-draft-latent", FORMAT, model_path, draft_size, tile_spec, int(seed), digest)
    return hashlib.blake2b("|".join(map(str, parts)).encode("utf-8"), digest_size=16).hexdigest()


class DraftLatentCache(DiskBackedTensorCache):
    """The normalized draft latent of one encode; shares its storage with ``PromptEmbedsCache``."""

    def __init__(self, capacity: int = 4) -> None:
        super().__init__(envs.FASTVIDEO_H3_DRAFT_LATENT_CACHE.get(), capacity, ("draft", ), "draft-latent", logger,
                         FORMAT)

    def get(self, key: str | None) -> torch.Tensor | None:
        entry = self._load(key)
        return None if entry is None else entry[0]

    def put(self, key: str | None, draft: torch.Tensor) -> None:
        self._store(key, draft)


__all__ = ["DraftLatentCache", "draft_latent_cache_key"]
