# SPDX-License-Identifier: Apache-2.0
"""Exact cross-request storage for the MiniMax-H3 Qwen3-VL conditioning output.

The text encoder is the largest component in the MiniMax-H3 stack, and on a unified-memory box (GB10 / Spark) it
cannot stay materialized next to the DiT, so the pipeline releases it after every conditioning stage. This module
stores its output, a pure function of the prompt presentation, keyed by a digest built in the conditioning stage, so
the same presentation skips the reload and the encode.

Off by default. ``FASTVIDEO_H3_PROMPT_EMBEDS_CACHE=memory`` keeps an in-process LRU; a directory also persists entries
across processes. The cached tensor is the encoder's own output, bit-identical, so this is an exact-tier optimization.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections import OrderedDict
from pathlib import Path

import torch

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

FORMAT = 1
_DISABLED = {"0", "off", "false", "no", "none", "disable", "disabled"}
_MEMORY_ONLY = "memory"


class DiskBackedTensorCache:
    """In-process LRU plus an optional on-disk directory, keyed by the calling stage's digest.

    ``setting`` is the cache's environment variable: unset, empty, or an off-word disables the cache, ``memory`` keeps
    it in process, anything else is the directory. An entry is one CPU tensor per name in ``fields``, cloned on the
    way out because callers may mutate what they get back.
    """

    def __init__(self, setting: str | None, capacity: int, fields: tuple[str, ...], label: str, log: logging.Logger,
                 version: int) -> None:
        value = str(setting).strip() if setting else None
        disabled = value is None or value.lower() in _DISABLED
        self._root = None if value is None or disabled or value.lower() == _MEMORY_ONLY else Path(value).expanduser()
        self._capacity = 0 if disabled else max(0, capacity)
        self._items: OrderedDict[str, tuple[torch.Tensor, ...]] = OrderedDict()
        self._fields, self._label, self._log, self._version = fields, label, log, version

    @property
    def enabled(self) -> bool:
        return self._capacity > 0

    def _load(self, key: str | None) -> tuple[torch.Tensor, ...] | None:
        if key is None or not self.enabled:
            return None
        entry = self._items.pop(key, None)
        if entry is not None:
            self._items[key] = entry
            return tuple(tensor.clone() for tensor in entry)
        if self._root is None:
            return None
        path = self._root / f"{key}.pt"
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            # stacklevel: the log line names the cache's own module.
            self._log.warning("Ignoring unreadable MiniMax-H3 %s cache entry %s", self._label, path, stacklevel=2)
            return None
        if not isinstance(payload, dict) or payload.get("format") != self._version:
            return None
        entry = tuple(payload[name] for name in self._fields)
        self._remember(key, entry)
        return tuple(tensor.clone() for tensor in entry)

    def _store(self, key: str | None, *tensors: torch.Tensor) -> None:
        if key is None or not self.enabled:
            return
        entry = tuple(tensor.detach().to("cpu", copy=True).contiguous() for tensor in tensors)
        self._remember(key, entry)
        if self._root is None:
            return
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            target = self._root / f"{key}.pt"
            # Unique per writer: two processes caching the same key must not share a temporary file.
            tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            try:
                torch.save({"format": self._version, **dict(zip(self._fields, entry, strict=True))}, tmp)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        except Exception:
            self._log.warning("Could not persist MiniMax-H3 %s cache entry %s",
                              self._label,
                              key,
                              exc_info=True,
                              stacklevel=2)

    def _remember(self, key: str, entry: tuple[torch.Tensor, ...]) -> None:
        self._items[key] = entry
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)


class PromptEmbedsCache(DiskBackedTensorCache):
    """``(prompt_embeds, text_token_tags)`` of one prompt presentation."""

    def __init__(self, capacity: int = 8) -> None:
        super().__init__(envs.FASTVIDEO_H3_PROMPT_EMBEDS_CACHE.get(), capacity, ("prompt_embeds", "text_token_tags"),
                         "prompt-embeds", logger, FORMAT)

    def get(self, key: str | None) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self._load(key)  # type: ignore[return-value]

    def put(self, key: str | None, prompt_embeds: torch.Tensor, text_token_tags: torch.Tensor) -> None:
        self._store(key, prompt_embeds, text_token_tags)


__all__ = ["PromptEmbedsCache"]
