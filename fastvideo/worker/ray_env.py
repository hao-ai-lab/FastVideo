# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Read the env vars that must not be copied from the driver to the Ray workers.
import json
import os

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)


def _read_excluded_env_file(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    try:
        with open(path) as handle:
            return set(json.load(handle))
    except json.JSONDecodeError:
        logger.warning(
            "Failed to parse %s. Using an empty set for non-carry-over env vars.",
            path,
        )
        return set()


def get_env_vars_to_copy(
    exclude_vars: set[str] | None = None,
    additional_vars: set[str] | None = None,
    destination: str | None = None,
) -> set[str]:
    config_file = os.path.join(envs.FASTVIDEO_CONFIG_ROOT.get(), "ray_non_carry_over_env_vars.json")
    non_carry_over = _read_excluded_env_file(config_file)
    blocked = non_carry_over | (exclude_vars or set())

    candidates: set[str] = set(additional_vars or ())
    for env_field in envs.environment_variables.values():
        candidates.add(env_field.name)
        candidates.update(env_field.deprecated_names)

    selected = candidates - blocked
    dest_suffix = f" to {destination}" if destination is not None else ""
    logger.info("RAY_NON_CARRY_OVER_ENV_VARS from config: %s", non_carry_over)
    logger.info(
        "Copying the following environment variables%s: %s",
        dest_suffix,
        [name for name in selected if name in os.environ],
    )
    logger.info("If certain env vars should NOT be copied, add them to %s file", config_file)
    return selected
