# SPDX-License-Identifier: Apache-2.0
from fastvideo.entrypoints.streaming.router.config import RouterConfig
from fastvideo.entrypoints.streaming.router.main import build_router_app, run_router
from fastvideo.entrypoints.streaming.router.registry import Replica, ReplicaHealth, ReplicaRegistry, ReplicaStatus

__all__ = [
    "Replica",
    "ReplicaHealth",
    "ReplicaRegistry",
    "ReplicaStatus",
    "RouterConfig",
    "build_router_app",
    "run_router",
]
