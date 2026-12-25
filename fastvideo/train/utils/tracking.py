# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from fastvideo.distributed import get_world_group
from fastvideo.training.trackers import Trackers, initialize_trackers

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import CheckpointConfig, TrackerConfig


def build_tracker(
    tracker_config: TrackerConfig,
    checkpoint_config: CheckpointConfig,
    *,
    config: dict[str, Any] | None,
) -> Any:
    active_trackers = list(tracker_config.trackers)
    if not active_trackers and str(tracker_config.project_name):
        active_trackers.append(Trackers.WANDB.value)
    if get_world_group().rank != 0:
        active_trackers = []

    base_dir = checkpoint_config.output_dir or os.getcwd()
    log_dir = os.path.join(base_dir, "tracker") if active_trackers else base_dir
    return initialize_trackers(
        active_trackers,
        experiment_name=tracker_config.project_name or "fastvideo",
        config=config if active_trackers else None,
        log_dir=log_dir,
        entity=tracker_config.entity or None,
        run_name=tracker_config.run_name or None,
    )
