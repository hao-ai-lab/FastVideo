# SPDX-License-Identifier: Apache-2.0
"""Per-session JSONL event logger.

Each session gets its own file under the configured log root. The internal UI
uses this format; keeping the same shape makes log tooling portable.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, TextIO

_FILENAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]")


@dataclass
class SessionLogEvent:
    """One line in the session JSONL file."""

    session_id: str
    event: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class SessionLogger:
    """Append-only, thread-safe JSONL logger keyed by session id."""

    def __init__(self, log_dir: str | None) -> None:
        self._log_dir = log_dir
        self._files: dict[str, tuple[TextIO, threading.Lock]] = {}
        self._registry_lock = threading.Lock()
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)

    def log(self, event: SessionLogEvent) -> None:
        opened = self._get_file(event.session_id)
        if opened is None:
            return
        handle, lock = opened
        line = json.dumps({
            "session_id": event.session_id,
            "event": event.event,
            "ts": event.ts,
            "payload": event.payload,
        })
        with lock, contextlib.suppress(ValueError):
            handle.write(line + "\n")
            handle.flush()

    def close(self, session_id: str) -> None:
        with self._registry_lock:
            opened = self._files.pop(session_id, None)
        if opened is None:
            return
        handle, lock = opened
        with lock, contextlib.suppress(Exception):
            handle.close()

    def close_all(self) -> None:
        with self._registry_lock:
            sids = list(self._files)
        for sid in sids:
            self.close(sid)

    def _get_file(self, session_id: str) -> tuple[TextIO, threading.Lock] | None:
        if self._log_dir is None:
            return None
        with self._registry_lock:
            if session_id in self._files:
                return self._files[session_id]
            # Defense-in-depth: session_id is server-generated UUID today,
            # but sanitize against path traversal in case future code paths
            # allow client-supplied ids.
            safe_id = _FILENAME_SANITIZE_RE.sub("_", session_id) or "unknown"
            path = os.path.join(self._log_dir, f"session-{safe_id}.jsonl")
            try:
                handle = open(path, "a", encoding="utf-8")  # noqa: SIM115
            except OSError:
                return None
            self._files[session_id] = handle, threading.Lock()
            return self._files[session_id]


__all__ = ["SessionLogEvent", "SessionLogger"]
