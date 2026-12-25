# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass
class ReplicaEndpoint:
    url: str
    name: str | None = None
    primary: bool = False
    weight: float = 1.0


@dataclass
class RouterConfig:
    host: str = "0.0.0.0"
    port: int = 9000
    replicas: list[ReplicaEndpoint] = field(default_factory=list)
    health_check_path: str = "/health"
    health_check_interval_seconds: float = 5.0
    health_check_timeout_seconds: float = 2.0
    failure_threshold: int = 3
    recovery_threshold: int = 2

    def __post_init__(self) -> None:
        if not self.replicas:
            raise ValueError("RouterConfig.replicas must list at least one replica")
        if self.health_check_interval_seconds <= 0:
            raise ValueError(f"health_check_interval_seconds must be > 0, got {self.health_check_interval_seconds}")
        if self.health_check_timeout_seconds <= 0:
            raise ValueError(f"health_check_timeout_seconds must be > 0, got {self.health_check_timeout_seconds}")
        if self.failure_threshold < 1:
            raise ValueError(f"failure_threshold must be >= 1, got {self.failure_threshold}")
        if self.recovery_threshold < 1:
            raise ValueError(f"recovery_threshold must be >= 1, got {self.recovery_threshold}")

        seen: set[str] = set()
        primaries = 0
        for ep in self.replicas:
            if not ep.url.startswith(("http://", "https://")):
                raise ValueError(f"ReplicaEndpoint.url must start with http:// or https://, got {ep.url!r}")
            parsed = urlparse(ep.url)
            if parsed.path not in ("", "/"):
                raise ValueError(
                    f"ReplicaEndpoint.url must be a base host[:port] URL without a path; "
                    f"got {ep.url!r} with path {parsed.path!r}. The router appends "
                    "`/health` and `/v1/stream` itself."
                )
            if parsed.query or parsed.fragment:
                raise ValueError(f"ReplicaEndpoint.url must not include query/fragment; got {ep.url!r}")
            if ep.url in seen:
                raise ValueError(
                    f"Duplicate ReplicaEndpoint.url {ep.url!r}; "
                    "router selection keys by URL so duplicates would silently collapse"
                )
            seen.add(ep.url)
            if ep.primary:
                primaries += 1

        if primaries > 1:
            raise ValueError(
                f"RouterConfig allows at most one primary replica; got {primaries}. "
                "Multi-primary load distribution is deferred \u2014 promote one replica to "
                "primary and treat the rest as secondaries."
            )


__all__ = ["ReplicaEndpoint", "RouterConfig"]
