# SPDX-License-Identifier: Apache-2.0
# adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/logger.py
"""Logging configuration for fastvideo."""
import datetime
import json
import logging
import os
import sys
from functools import lru_cache, partial
from logging import Logger
from logging.config import dictConfig
from types import MethodType
from typing import Any, cast

import fastvideo.envs as envs

RED = '\033[91m'
GREEN = '\033[92m'
RESET = '\033[0;0m'

_warned_local_main_process = False
_warned_main_process = False

_FORMAT = "%(levelname)s %(asctime)s.%(msecs)03d [%(filename)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"


def _default_logging_config() -> dict[str, Any]:
    return {
        "formatters": {
            "fastvideo": {
                "class": "fastvideo.logging_utils.NewLineFormatter",
                "datefmt": _DATE_FORMAT,
                "format": envs.FASTVIDEO_LOGGING_PREFIX.get() + _FORMAT,
            },
        },
        "handlers": {
            "fastvideo": {
                "class": "logging.StreamHandler",
                "formatter": "fastvideo",
                "level": envs.FASTVIDEO_LOGGING_LEVEL.get(),
                "stream": "ext://sys.stdout",
            },
        },
        "loggers": {
            "fastvideo": {
                "handlers": ["fastvideo"],
                "level": "DEBUG",
                "propagate": False,
            },
        },
        "root": {
            "handlers": ["fastvideo"],
            "level": "DEBUG",
        },
        "version": 1,
        "disable_existing_loggers": False
    }


@lru_cache
def _print_info_once(logger: Logger, msg: str) -> None:
    # The process-aware info wrapper owns stacklevel; passing it here would
    # supply the keyword twice when the wrapper delegates to Logger.log.
    logger.info(msg)


@lru_cache
def _print_warning_once(logger: Logger, msg: str) -> None:
    # Set the stacklevel to 2 to print the original caller's line info
    logger.warning(msg, stacklevel=2)


def _info(logger: Logger,
          msg: object,
          *args: Any,
          main_process_only: bool = False,
          local_main_process_only: bool = True,
          **kwargs: Any) -> None:
    """Process-aware INFO level logging.

    Args:
        main_process_only: If True, only log if this is the global main process (RANK=0)
        local_main_process_only: If True, only log if this is the local main process (LOCAL_RANK=0)
        **kwargs: Passed to logger.log; ``stacklevel`` defaults to 2 to show the original caller's location

    When both flags are True, either condition is enough to log; when both are False, every process logs.
    FASTVIDEO_LOG_ALL_PROCESSES=1 overrides this and logs from every process. It is read at call time, so it
    can be set after importing fastvideo.
    """
    global _warned_local_main_process, _warned_main_process

    kwargs.setdefault("stacklevel", 2)
    if envs.FASTVIDEO_LOG_ALL_PROCESSES.get():
        logger.log(logging.INFO, msg, *args, **kwargs)
        return

    is_distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
    except Exception:
        local_rank = rank = 0

    if ((main_process_only and rank == 0) or (local_main_process_only and local_rank == 0)
            or not (main_process_only or local_main_process_only)):
        logger.log(logging.INFO, msg, *args, **kwargs)

    # Only show process-awareness warnings when actually running distributed
    if is_distributed and local_main_process_only and not _warned_local_main_process:
        logger.warning(
            '%s By default, logger.info(..) will only log from the local main process. Set logger.info(..., is_local_main_process=False) to log from all processes.%s',
            GREEN, RESET)
        _warned_local_main_process = True
    if is_distributed and main_process_only and not _warned_main_process:
        logger.warning('%s is_main_process_only is set to True, logging only from the main (RANK==0) process.%s', GREEN,
                       RESET)
        _warned_main_process = True


class _FastvideoLogger(Logger):
    """
    Note:
        This class is just to provide type information.
        We actually patch the methods directly on the :class:`logging.Logger`
        instance to avoid conflicting with other libraries such as
        `intel_extension_for_pytorch.utils._logger`.
    """

    def info_once(self, msg: str) -> None:
        """As :meth:`info`, but subsequent calls with the same message are silently dropped."""
        _print_info_once(self, msg)

    def warning_once(self, msg: str) -> None:
        """As :meth:`warning`, but subsequent calls with the same message are silently dropped."""
        _print_warning_once(self, msg)

    def info(  # type: ignore[override]
            self,
            msg: object,
            *args: Any,
            main_process_only: bool = False,
            local_main_process_only: bool = True,
            **kwargs: Any) -> None:
        _info(self,
              msg,
              *args,
              main_process_only=main_process_only,
              local_main_process_only=local_main_process_only,
              **kwargs)


def _configure_fastvideo_root_logger() -> None:
    configure_logging = envs.FASTVIDEO_CONFIGURE_LOGGING.get()
    logging_config_path = envs.FASTVIDEO_LOGGING_CONFIG_PATH.get()

    if not configure_logging and logging_config_path:
        raise RuntimeError("FASTVIDEO_CONFIGURE_LOGGING evaluated to false, but "
                           "FASTVIDEO_LOGGING_CONFIG_PATH was given. FASTVIDEO_LOGGING_CONFIG_PATH "
                           "implies FASTVIDEO_CONFIGURE_LOGGING. Please enable "
                           "FASTVIDEO_CONFIGURE_LOGGING or unset FASTVIDEO_LOGGING_CONFIG_PATH.")

    logging_config = _default_logging_config() if configure_logging else {}
    if logging_config_path:
        if not os.path.exists(logging_config_path):
            raise RuntimeError("Could not load logging config. File does not exist: %s", logging_config_path)
        with open(logging_config_path, encoding="utf-8") as file:
            logging_config = json.load(file)
        if not isinstance(logging_config, dict):
            raise ValueError("Invalid logging config. Expected Dict, got %s.", type(logging_config).__name__)

    for formatter in logging_config.get("formatters", {}).values():
        # This provides backwards compatibility after #10134.
        if formatter.get("class") == "fastvideo.logging.NewLineFormatter":
            formatter["class"] = "fastvideo.logging_utils.NewLineFormatter"

    if logging_config:
        dictConfig(logging_config)


def init_logger(name: str) -> _FastvideoLogger:
    """Get a logger, ensuring that the root fastvideo logger has already been configured."""
    logger = logging.getLogger(name)
    methods_to_patch = {"info_once": _print_info_once, "warning_once": _print_warning_once, "info": _info}
    for method_name, method in methods_to_patch.items():
        setattr(logger, method_name, MethodType(method, logger))  # type: ignore[arg-type]

    return cast(_FastvideoLogger, logger)


# Thread-safe: the module is only imported once, guaranteed by the Python GIL.
_configure_fastvideo_root_logger()

logger = init_logger(__name__)


def _trace_calls(log_path, root_dir, frame, event, arg=None):
    if event in ('call', 'return'):
        code = frame.f_code
        if not code.co_filename.startswith(root_dir):
            # only log the functions in the fastvideo root_dir
            return
        try:
            caller = frame.f_back
            if caller is not None:
                peer = f"{caller.f_code.co_name} in {caller.f_code.co_filename}:{caller.f_lineno}"
            else:
                peer = " in :0"  # initial frame
            verb, link = ("Call to", "from") if event == 'call' else ("Return from", "to")
            with open(log_path, 'a') as f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
                f.write(f"{ts} {verb} {code.co_name} in {code.co_filename}:{frame.f_lineno} {link} {peer}\n")
        except NameError:
            # modules are deleted during shutdown
            pass
    return partial(_trace_calls, log_path, root_dir)


def enable_trace_function_call(log_file_path: str, root_dir: str | None = None):
    """Log every function call in code under `root_dir` (default: the fastvideo root) to `log_file_path`.

    This is useful for debugging hangs or crashes. It is thread-level: only the calling thread is traced.
    """
    logger.warning("Function-call tracing is enabled. It will record every"
                   " function executed by Python. This will slow down the code. It "
                   "is suggested to be used for debugging hang or crashes only.")
    logger.info("Trace frame log is saved to %s", log_file_path)
    if root_dir is None:
        root_dir = os.path.dirname(os.path.dirname(__file__))
    sys.settrace(partial(_trace_calls, log_file_path, root_dir))
