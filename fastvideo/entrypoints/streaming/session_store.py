# SPDX-License-Identifier: Apache-2.0
"""Session state store for the FastVideo streaming server.

Continuation state (decoded frames + audio latents from the previous segment)
stays server-side so the client doesn't re-upload multi-megabyte tensors with
each WebSocket message. Large tensor payloads are kept out of the JSON payload
via an accompanying :class:`BlobStore`; the two are separate types so blobs and
session metadata can use different backends.
"""
from __future__ import annotations

import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator

from fastvideo.api.schema import ContinuationState


class BlobStore(ABC):
    """Opaque byte-blob storage keyed by id."""

    @abstractmethod
    def put(self, data: bytes, *, mime: str = "application/octet-stream") -> str:
        """Store ``data`` and return a blob id for later retrieval."""

    @abstractmethod
    def get(self, blob_id: str) -> bytes:
        """Load a previously stored blob. Raises ``KeyError`` if absent."""

    @abstractmethod
    def drop(self, blob_id: str) -> None:
        """Remove a blob. Missing ids are a no-op."""

    @abstractmethod
    def __contains__(self, blob_id: str) -> bool:
        ...


class InMemoryBlobStore(BlobStore):
    """Thread-safe in-memory :class:`BlobStore` for single-process servers.

    No eviction: callers must :meth:`drop` a blob when its owning state is
    replaced or the session ends.
    """

    def __init__(self) -> None:
        self._blobs: dict[str, tuple[bytes, str]] = {}
        self._lock = threading.Lock()

    def put(self, data: bytes, *, mime: str = "application/octet-stream") -> str:
        blob_id = uuid.uuid4().hex
        with self._lock:
            self._blobs[blob_id] = data, mime
        return blob_id

    def get(self, blob_id: str) -> bytes:
        with self._lock:
            record = self._blobs.get(blob_id)
        if record is None:
            raise KeyError(f"Unknown blob id: {blob_id}")
        return record[0]

    def drop(self, blob_id: str) -> None:
        with self._lock:
            self._blobs.pop(blob_id, None)

    def __contains__(self, blob_id: str) -> bool:
        with self._lock:
            return blob_id in self._blobs

    def __len__(self) -> int:
        with self._lock:
            return len(self._blobs)


class SessionStore(ABC):
    """Keyed store for per-session continuation state.

    The streaming server calls :meth:`store` after each segment and
    :meth:`snapshot` when a client asks for an exportable state.
    """

    @abstractmethod
    def store(self, session_id: str, state: ContinuationState) -> None:
        """Persist ``state`` for ``session_id``, replacing any prior value."""

    @abstractmethod
    def snapshot(self, session_id: str) -> ContinuationState | None:
        """Return the current state for ``session_id`` (or ``None``)."""

    @abstractmethod
    def hydrate(self, state: ContinuationState, *, session_id: str | None = None) -> str:
        """Install ``state`` at ``session_id``, overwriting any prior state, or at a fresh id when ``None``."""

    @abstractmethod
    def drop(self, session_id: str) -> None:
        """Forget a session. Missing ids are a no-op."""

    @abstractmethod
    def __contains__(self, session_id: str) -> bool:
        ...

    @abstractmethod
    def __iter__(self) -> Iterator[str]:
        ...


class InMemorySessionStore(SessionStore):
    """Thread-safe in-memory :class:`SessionStore` for single-process servers.

    No eviction / TTL / bounded capacity: sessions only leave via :meth:`drop`.
    The server must bound growth and drop any :class:`BlobStore` blobs a state
    references; this class does not know about blobs.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, ContinuationState] = {}
        self._lock = threading.Lock()

    def store(self, session_id: str, state: ContinuationState) -> None:
        with self._lock:
            self._sessions[session_id] = state

    def snapshot(self, session_id: str) -> ContinuationState | None:
        with self._lock:
            return self._sessions.get(session_id)

    def hydrate(self, state: ContinuationState, *, session_id: str | None = None) -> str:
        sid = session_id or uuid.uuid4().hex
        with self._lock:
            self._sessions[sid] = state
        return sid

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def __contains__(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._sessions))

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)


__all__ = ["BlobStore", "InMemoryBlobStore", "InMemorySessionStore", "SessionStore"]
