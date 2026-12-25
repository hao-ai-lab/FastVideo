# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/utils.py

import argparse
import ctypes
import hashlib
import importlib
import importlib.util
import inspect
import ipaddress
import json
import math
import multiprocessing
from multiprocessing.context import BaseContext
import os
import signal
import socket
import sys
import tempfile
import warnings
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache, partial, wraps, cache
from pathlib import Path
from typing import Any, TextIO, TypeVar, cast

import cloudpickle
import filelock
import imageio
import numpy as np
import torch
from torchvision.utils import make_grid
import yaml
from diffusers.loaders.lora_base import (_best_guess_weight_name)  # watch out for potetential removal from diffusers
from einops import rearrange
from huggingface_hub import snapshot_download
from remote_pdb import RemotePdb
from torch.distributed.fsdp import MixedPrecisionPolicy

import fastvideo.envs as envs
from fastvideo.logger import init_logger

logger = init_logger(__name__)

T = TypeVar("T")

# TODO(will): used to convert fastvideo_args.precision to torch.dtype. Find a
# cleaner way to do this.
PRECISION_TO_TYPE = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

STR_BACKEND_ENV_VAR: str = "FASTVIDEO_ATTENTION_BACKEND"


def find_nccl_library() -> str:
    """Return FASTVIDEO_NCCL_SO_PATH, or the library that `ctypes` can find once `torch` is imported."""
    so_file = envs.FASTVIDEO_NCCL_SO_PATH.get()
    if so_file:
        logger.info("Found nccl from environment variable FASTVIDEO_NCCL_SO_PATH=%s", so_file)
        return str(so_file)
    if torch.version.cuda is not None:
        so_file = "libnccl.so.2"
    elif torch.version.hip is not None:
        so_file = "librccl.so.1"
    else:
        raise ValueError("NCCL only supports CUDA and ROCm backends.")
    logger.info("Found nccl from library %s", so_file)
    return so_file


def find_hccl_library() -> str:
    """Return FASTVIDEO_HCCL_SO_PATH, or the library that `ctypes` can find once `torch` is imported."""
    so_file = envs.FASTVIDEO_HCCL_SO_PATH.get()
    if so_file:
        logger.info("Found hccl from environment variable FASTVIDEO_HCCL_SO_PATH=%s", so_file)
        return so_file
    if torch.version.cann is None:  # codespell:ignore cann
        raise ValueError("HCCL only supports Ascend NPU backends.")
    logger.info("Found hccl from library %s", "libhccl.so")
    return "libhccl.so"


prev_set_stream = torch.cuda.set_stream

_current_stream = None


def _patched_set_stream(stream: torch.cuda.Stream | None) -> None:
    global _current_stream
    _current_stream = stream
    if stream is not None:
        prev_set_stream(stream)


torch.cuda.set_stream = _patched_set_stream


def current_stream() -> torch.cuda.Stream | None:
    """Cheap replacement for `torch.cuda.current_stream()`, which constructs a new stream object at each call.

    The patched `torch.cuda.set_stream` above tracks the current stream, assuming that no C/C++ code calls
    `torch._C._cuda_setStream`.
    """
    from fastvideo.platforms import current_platform

    if not current_platform.is_cuda_alike():
        return None

    global _current_stream
    if _current_stream is None:
        # No stream was set yet, so return the default one. On ROCm the default 0 stream hurts performance in
        # combination with RCCL, so create a dedicated stream per process.
        _current_stream = torch.cuda.Stream() if current_platform.is_rocm() else torch.cuda.current_stream()
    return _current_stream


class StoreBoolean(argparse.Action):

    def __init__(self, option_strings, dest, default=False, required=False, help=None):
        super().__init__(option_strings=option_strings,
                         dest=dest,
                         nargs='?',
                         const=True,
                         default=default,
                         required=required,
                         help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        if values is None:
            value = True
        elif isinstance(values, str):
            if values.lower() not in ("true", "false"):
                raise ValueError(f"Invalid boolean value: {values}. "
                                 "Expected 'true' or 'false'.")
            value = values.lower() == "true"
        else:
            value = bool(values)
        setattr(namespace, self.dest, value)


class SortedHelpFormatter(argparse.HelpFormatter):
    """SortedHelpFormatter that sorts arguments by their option strings."""

    def add_arguments(self, actions):
        actions = sorted(actions, key=lambda x: x.option_strings)
        super().add_arguments(actions)


class FlexibleArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that allows both underscore and dash in names."""

    _DEFER_CONFIG_SUBCOMMANDS = frozenset({"generate", "serve"})

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault('formatter_class', SortedHelpFormatter)
        super().__init__(*args, **kwargs)

    def parse_args(  # type: ignore[override]
            self, args=None, namespace=None) -> argparse.Namespace:
        namespace, unknown = self.parse_known_args(args, namespace)
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        return namespace

    def parse_known_args(  # type: ignore[override]
            self, args=None, namespace=None) -> tuple[argparse.Namespace, list[str]]:
        if args is None:
            args = sys.argv[1:]

        if '--config' in args and not self._should_defer_config_loading(args):
            args = self._pull_args_from_config(args)

        # Convert underscores to dashes in argument names; dotted names keep theirs.
        processed_args = []
        for arg in args:
            if arg.startswith('--'):
                key, sep, value = arg.partition('=')
                if '.' not in key:
                    key = '--' + key[2:].replace('_', '-')
                arg = key + sep + value
            processed_args.append(arg)

        namespace, unknown = super().parse_known_args(processed_args, namespace)

        # Track which arguments were explicitly provided
        namespace._provided = set()
        i = 0
        while i < len(args):
            arg = args[i]
            i += 1
            if arg.startswith('--'):
                namespace._provided.add(arg.split('=')[0][2:].replace('-', '_'))
                # Skip the value of the --key value format if there is one
                if '=' not in arg and i < len(args) and not args[i].startswith('-'):
                    i += 1

        return namespace, unknown  # type: ignore[no-any-return]

    def _should_defer_config_loading(self, args: list[str]) -> bool:
        if getattr(self, "defer_config_loading", False):
            return True
        subcommand = next((arg for arg in args if not arg.startswith('-')), None)
        if subcommand in self._DEFER_CONFIG_SUBCOMMANDS:
            return True
        return self.prog.split()[-1] in self._DEFER_CONFIG_SUBCOMMANDS

    def _pull_args_from_config(self, args: list[str]) -> list[str]:
        """Replace `--config FILE` with the arguments from that file.

        They are inserted right after the subcommand (and after the model tag for `serve`), before the
        rest of the CLI args, which enforces the precedence cli > config > defaults.
        """
        assert args.count('--config') <= 1, "More than one config file specified!"

        index = args.index('--config')
        if index == len(args) - 1:
            raise ValueError("No config file specified! \
                             Please check your command-line arguments.")

        config_args = self._load_config_file(args[index + 1])
        head = 1
        if args[0] == "serve":
            if index == 1:
                raise ValueError("No model_tag specified! Please check your command-line"
                                 " arguments.")
            head = 2
        return args[:head] + config_args + args[head:index] + args[index + 2:]

    def _load_config_file(self, file_path: str) -> list[str]:
        """Load a yaml file as a flat list of argparse-style arguments.

        `{port: 12323, vae_config: {load_encoder: false}}` becomes
        `['--port', '12323', '--vae_config.load_encoder', 'false']`.
        """
        extension: str = file_path.split('.')[-1]
        if extension not in ('yaml', 'yml', 'json'):
            raise ValueError("Config file must be of a yaml/yml/json type.\
                              %s supplied", extension)

        try:
            with open(file_path) as config_file:
                config = yaml.safe_load(config_file)
        except Exception as ex:
            logger.error("Unable to read the config file at %s. \
                Make sure path is correct", file_path)
            raise ex

        store_boolean_arguments = [action.dest for action in self._actions if isinstance(action, StoreBoolean)]
        processed_args: list[str] = []

        def process_dict(prefix: str, d: dict[str, Any]):
            for key, value in d.items():
                full_key = f"{prefix}.{key}" if prefix else key

                if isinstance(value, dict):
                    process_dict(full_key, value)
                    continue
                processed_args.append('--' + full_key)
                if isinstance(value, bool) and full_key not in store_boolean_arguments:
                    if not value:
                        processed_args.append('false')
                elif isinstance(value, list):
                    processed_args.extend(str(item) for item in value)
                else:
                    processed_args.append(str(value))

        process_dict("", config)

        return processed_args


def get_lock(model_name_or_path: str):
    lock_dir = tempfile.gettempdir()
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hashlib.sha256(model_name.encode()).hexdigest() + model_name + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    return filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)


def warn_for_unimplemented_methods(cls: type[T]) -> type[T]:
    """
    A replacement for `abc.ABC` that logs a warning, instead of failing to instantiate, when a subclass does not
    implement a method whose base version contains `raise NotImplementedError`.
    """

    original_init = cls.__init__

    def find_unimplemented_methods(self: object):
        unimplemented_methods = []
        for attr_name in dir(self):
            # bypass inner method
            if attr_name.startswith('_'):
                continue

            try:
                attr = getattr(self, attr_name)
                # get the func of callable method
                if callable(attr):
                    attr_func = attr.__func__
            except AttributeError:
                continue
            src = inspect.getsource(attr_func)
            if "NotImplementedError" in src:
                unimplemented_methods.append(attr_name)
        if unimplemented_methods:
            msg = f"Methods {','.join(unimplemented_methods)} not implemented in {self}"
            logger.warning(msg)

    @wraps(original_init)
    def wrapped_init(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        find_unimplemented_methods(self)

    type.__setattr__(cls, '__init__', wrapped_init)
    return cls


def align_to(value: int, alignment: int) -> int:
    """Round a height or width up to a multiple of `alignment`."""
    return int(math.ceil(value / alignment) * alignment)


def resolve_obj_by_qualname(qualname: str) -> Any:
    """
    Resolve an object by its fully qualified name.
    """
    module_name, obj_name = qualname.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), obj_name)


# From vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/utils.py
def import_pynvml():
    """
    Return our vendored copy of `nvidia-ml-py`'s `pynvml`, which reads GPU status without initializing CUDA.

    The unofficial `pynvml` package before version 12.0 provides a module of the same name, so having both
    installed (as in `nvcr.io/nvidia/pytorch:24.12-py3`) causes errors; see
    https://github.com/vllm-project/vllm/issues/12847.
    """
    import fastvideo.third_party.pynvml as pynvml
    return pynvml


def _split_hf_repo_subfolder(model_name_or_path: str) -> tuple[str, str | None]:
    """Split an ``org/repo/subfolder`` reference into its Hub coordinates."""
    parts = model_name_or_path.split("/")
    if len(parts) < 3 or model_name_or_path.startswith(("/", ".")) or "" in parts:
        return model_name_or_path, None

    sub_parts = parts[2:]
    if any(part in (".", "..") for part in sub_parts) or any(char in part for part in sub_parts for char in "*?["):
        raise ValueError(f"Invalid umbrella-repo subfolder in {model_name_or_path!r}: "
                         "`.`/`..` segments and glob metacharacters (`*`, `?`, `[`) "
                         "are not allowed.")
    return "/".join(parts[:2]), "/".join(sub_parts)


def maybe_download_model(
    model_name_or_path: str,
    local_dir: str | None = None,
    download: bool = True,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> str:
    """
    Return a local path for a model, downloading it from the Hugging Face Hub if needed.

    Args:
        model_name_or_path: Local path, Hub model ID, or an ``org/repo/subfolder`` reference to an "umbrella"
            repo that holds several pipeline variants. For the last form only the subfolder's blobs are
            downloaded and the returned path points inside that subfolder.
        local_dir: Local directory to save the model
        download: Whether to download the model from Hugging Face Hub
        revision: Optional immutable Hub revision.
        allow_patterns: Optional Hub glob patterns limiting downloaded files.
            Local paths are returned unchanged. For umbrella references, the
            patterns are interpreted relative to the selected subfolder.
    """
    if os.path.exists(model_name_or_path):
        logger.info("Model already exists locally at %s", model_name_or_path)
        return model_name_or_path

    # HF Hub repo ids are exactly two components ("org/name"); anything more is always a subfolder reference.
    repo_id, subfolder = _split_hf_repo_subfolder(model_name_or_path)
    try:
        if subfolder is not None:
            logger.info("Downloading umbrella-repo subfolder %s/%s from HF Hub...", repo_id, subfolder)
            subfolder_allow_patterns = ([f"{subfolder}/{pattern}" for pattern in allow_patterns]
                                        if allow_patterns is not None else [f"{subfolder}/**"])
            with get_lock(model_name_or_path):
                snapshot_root = snapshot_download(repo_id=repo_id,
                                                  allow_patterns=subfolder_allow_patterns,
                                                  local_dir=local_dir,
                                                  revision=revision)
            # Defense-in-depth: ensure the resolved subfolder path stays
            # inside the snapshot root and that snapshot_download actually
            # populated it (allow_patterns can match nothing silently).
            snapshot_real = os.path.realpath(snapshot_root)
            local_path = os.path.realpath(os.path.join(snapshot_root, subfolder))
            if local_path != snapshot_real and not local_path.startswith(snapshot_real + os.sep):
                raise ValueError(f"Resolved umbrella-repo path {local_path!r} escapes the "
                                 f"snapshot root {snapshot_real!r}.")
            if not os.path.isdir(local_path):
                raise ValueError(f"Subfolder {subfolder!r} was not found inside the snapshot of "
                                 f"{repo_id!r}; verify it exists in the umbrella repo.")
            logger.info("Downloaded subfolder to %s", local_path)
            return str(local_path)

        logger.info("Downloading model snapshot from HF Hub for %s...", model_name_or_path)
        with get_lock(model_name_or_path):
            local_path = snapshot_download(repo_id=model_name_or_path,
                                           allow_patterns=allow_patterns,
                                           ignore_patterns=["*.onnx", "*.msgpack"],
                                           local_dir=local_dir,
                                           revision=revision)
        logger.info("Downloaded model to %s", local_path)
        return str(local_path)
    except Exception as e:
        raise ValueError(f"Could not find model at {model_name_or_path} and failed to download from HF Hub: {e}") from e


def maybe_download_lora(model_name_or_path: str, local_dir: str | None = None, download: bool = True) -> str:
    """Return the local path of a LoRA weight file, downloading its repo from the Hugging Face Hub if needed."""
    if os.path.isfile(model_name_or_path):
        return model_name_or_path

    local_path = maybe_download_model(model_name_or_path, local_dir, download)
    weight_name = _best_guess_weight_name(model_name_or_path, file_extension=".safetensors")
    # Without a weight name, assume local_path is already the full path
    return local_path if weight_name is None else os.path.join(local_path, weight_name)


def verify_model_config_and_directory(
    model_path: str,
    required_component_dirs: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """
    Verify a model directory's Diffusers manifest and return it as a dictionary.

    ``required_component_dirs`` lists the component directories that the selected pipeline requires. ``None``
    preserves full-snapshot validation; an empty collection validates only the manifest.
    """
    # Some Diffusers checkpoints publish a modular manifest instead of model_index.json.
    config_filename = next(
        (name for name in ("model_index.json", "modular_model_index.json")
         if os.path.isfile(os.path.join(model_path, name))),
        None,
    )
    if config_filename is None:
        raise ValueError(f"Model directory {model_path} does not contain model_index.json or "
                         "modular_model_index.json. Only Hugging Face Diffusers format is supported.")

    with open(os.path.join(model_path, config_filename)) as f:
        config = json.load(f)

    if required_component_dirs is not None:
        for component_dir in required_component_dirs:
            if not os.path.isdir(os.path.join(model_path, component_dir)):
                raise ValueError(f"Model directory {model_path} is missing the selected "
                                 f"{component_dir}/ component directory.")
    else:
        # Full snapshots keep the historical invariant that transformer/ is
        # present and every active manifest component exists locally.
        # Explicitly marked offline preprocessor trees contain only frozen
        # encoders and avoid duplicating a DiT that will never be loaded.
        preprocessor_only = config.get("_fastvideo_preprocessor_only") is True
        if not preprocessor_only and not os.path.exists(os.path.join(model_path, "transformer")):
            raise ValueError(f"Model directory {model_path} does not contain a transformer/ directory.")

        # Diffusers convention: component entries start with [library, class]; modular manifests may append
        # loading metadata, which FastVideo does not need. Any other value, including a list whose first
        # element isn't a string, is scalar/tuple pipeline metadata (e.g. boundary_ratio), and a None first
        # element marks a disabled component (matches composed_pipeline_base.py). Pipelines that lazy-load
        # shared components from upstream HF repos omit the key, so only enforce "declared, active, but
        # missing on disk". Tokenizers are skipped because they often share a directory with their text
        # encoder (e.g. LTX2's gemma tokenizer lives under text_encoder/gemma/); the pipeline subclass
        # resolves that fallback at load time.
        for key, value in config.items():
            if key.startswith("_") or key == "transformer" or key.startswith("tokenizer"):
                continue
            if not isinstance(value, list) or not value or not isinstance(value[0], str):
                continue
            if not os.path.exists(os.path.join(model_path, key)):
                raise ValueError(f"Model directory {model_path} declares `{key}` in "
                                 f"{config_filename} but is missing the {key}/ subfolder.")

    if "_diffusers_version" not in config:
        raise ValueError(f"{config_filename} does not contain _diffusers_version")

    logger.info("Diffusers version: %s", config["_diffusers_version"])
    return cast(dict[str, Any], config)


def maybe_download_model_index(model_name_or_path: str, revision: str | None = None) -> dict[str, Any]:
    """
    Return the parsed model_index.json or modular_model_index.json of a local path or HF Hub model ID.

    ``revision`` is an optional immutable Hub revision.
    """
    from huggingface_hub import hf_hub_download

    # This helper resolves manifests only; component validation happens after
    # the concrete pipeline has selected its required directories.
    if os.path.exists(model_name_or_path):
        return verify_model_config_and_directory(model_name_or_path, required_component_dirs=[])

    # For remote models, download only the small manifest. No ``local_dir``:
    # the default path serves from (and populates) the shared HF cache, so
    # repeat builds skip the copy and a warm cache keeps working offline.
    try:
        repo_id, subfolder = _split_hf_repo_subfolder(model_name_or_path)
        from huggingface_hub.utils import EntryNotFoundError

        prefix = f"{subfolder}/" if subfolder else ""
        config_filename = "model_index.json"
        try:
            model_index_path = hf_hub_download(repo_id=repo_id, filename=prefix + config_filename, revision=revision)
        except EntryNotFoundError:
            config_filename = "modular_model_index.json"
            model_index_path = hf_hub_download(repo_id=repo_id, filename=prefix + config_filename, revision=revision)

        with open(model_index_path) as f:
            config: dict[str, Any] = json.load(f)

        for field in ("_class_name", "_diffusers_version"):
            if field not in config:
                raise ValueError(f"{config_filename} for {model_name_or_path} does not contain {field} field")

        config["pipeline_name"] = config["_class_name"]
        logger.info("Downloaded %s for %s, pipeline: %s", config_filename, model_name_or_path, config["_class_name"])
        return config
    except Exception as e:
        raise ValueError(f"Failed to download or parse a Diffusers manifest for {model_name_or_path}: {e}") from e


def read_optional_model_json(model_name_or_path: str,
                             relative_path: str,
                             revision: str | None = None) -> dict[str, Any] | None:
    """Read one JSON file of a local model directory or Hub repo; None when the model has no such file.

    For a Hub repo only that file is downloaded, into the shared HF cache, so
    a run can read small checkpoint metadata before any component weights.
    """
    if os.path.exists(model_name_or_path):
        path = os.path.join(model_name_or_path, relative_path)
        if not os.path.isfile(path):
            return None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        repo_id, subfolder = _split_hf_repo_subfolder(model_name_or_path)
        filename = f"{subfolder}/{relative_path}" if subfolder else relative_path
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        except EntryNotFoundError:
            return None
    with open(path, encoding="utf-8") as f:
        return cast(dict[str, Any], json.load(f))


# Token variables that `huggingface_hub` itself reads, in its priority order.
HF_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
# FastVideo-specific token names, kept as deprecated aliases until the next
# minor release.
DEPRECATED_HF_TOKEN_ENV_VARS = ("HUGGINGFACE_HUB_TOKEN", "HF_API_KEY")


def resolve_hf_token() -> str | None:
    """Return the first non-empty Hugging Face token from the environment.

    Reads `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then the deprecated
    FastVideo-specific aliases `HUGGINGFACE_HUB_TOKEN` and `HF_API_KEY`,
    which log a deprecation warning. Does not mutate `os.environ`.
    """
    for name in HF_TOKEN_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    for name in DEPRECATED_HF_TOKEN_ENV_VARS:
        value = os.environ.get(name)
        if value:
            logger.warning_once(f"{name} is deprecated and will be removed in the next minor release; "
                                f"set HF_TOKEN instead.")
            return value
    return None


def update_environment_variables(envs: dict[str, str]):
    for k, v in envs.items():
        if k in os.environ and os.environ[k] != v:
            logger.warning("Overwriting environment variable %s "
                           "from '%s' to '%s'", k, os.environ[k], v)
        os.environ[k] = v


def run_method(obj: Any, method: str | bytes | Callable, args: tuple[Any], kwargs: dict[str, Any]) -> Any:
    """
    Call `method` on `obj`: a method name, a callable, or a callable serialized with cloudpickle.
    """
    if isinstance(method, bytes):
        func = partial(cloudpickle.loads(method), obj)
    elif isinstance(method, str):
        try:
            func = getattr(obj, method)
        except AttributeError:
            raise NotImplementedError(f"Method {method!r} is not"
                                      " implemented.") from None
    else:
        func = partial(method, obj)  # type: ignore
    return func(*args, **kwargs)


def shallow_asdict(obj) -> dict[str, Any]:
    if not is_dataclass(obj):
        raise TypeError("Expected dataclass instance")
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


# TODO: validate that this is fine
def kill_itself_when_parent_died() -> None:
    """Ask the kernel to SIGKILL this process when the parent worker manager dies."""
    PR_SET_PDEATHSIG = 1
    import platform
    if platform.system() == "Linux":
        ctypes.CDLL("libc.so.6").prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    else:
        logger.warning("kill_itself_when_parent_died is only supported in linux.")


def get_exception_traceback() -> str:
    return "".join(traceback.format_exception(*sys.exc_info()))


class TypeBasedDispatcher:

    def __init__(self, mapping: list[tuple[type, Callable]]):
        self._mapping = mapping

    def __call__(self, obj: Any):
        for ty, fn in self._mapping:
            if isinstance(obj, ty):
                return fn(obj)
        raise ValueError(f"Invalid object: {obj}")


# For non-torch.distributed debugging
def remote_breakpoint() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("localhost", 0))  # Let the OS pick an ephemeral port.
        port = s.getsockname()[1]
        RemotePdb(host="localhost", port=port).set_trace()


@dataclass
class MixedPrecisionState:
    param_dtype: torch.dtype | None = None
    reduce_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    compute_dtype: torch.dtype | None = None
    mp_policy: MixedPrecisionPolicy | None = None


# Thread-local storage for mixed precision state
_mixed_precision_state = threading.local()


def get_mixed_precision_state() -> MixedPrecisionState:
    """Get the current mixed precision state."""
    if not hasattr(_mixed_precision_state, 'state'):
        raise ValueError("Mixed precision state not set")
    return cast(MixedPrecisionState, _mixed_precision_state.state)


def set_mixed_precision_policy(
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    output_dtype: torch.dtype | None = None,
    mp_policy: MixedPrecisionPolicy | None = None,
):
    """Set the parameter, gradient-reduction and output dtypes of the current thread's mixed precision policy."""
    _mixed_precision_state.state = MixedPrecisionState(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )


def get_compute_dtype() -> torch.dtype:
    """Return the mixed precision policy's param dtype, or get_default_dtype() if no policy is set."""
    if not hasattr(_mixed_precision_state, 'state'):
        return torch.get_default_dtype()
    return get_mixed_precision_state().param_dtype


def dict_to_3d_list(
    mask_strategy: dict[str, Any] | None = None,
    t_max: int | None = None,
    l_max: int | None = None,
    h_max: int | None = None,
) -> list[list[list[torch.Tensor | None]]]:
    """
    Convert a dictionary of mask tensors with "t_l_h" keys to a 3D list.

    The output shape is (t_max, l_max, h_max) if all three are given and is inferred from the data if all are None.
    Entries outside that shape are silently ignored.
    """
    if mask_strategy is None:
        assert t_max is not None and l_max is not None and h_max is not None, (
            "If mask_strategy is None, you must provide t_max, l_max, and h_max")
        return [[[None for _ in range(h_max)] for _ in range(l_max)] for _ in range(t_max)]

    indices = [tuple(map(int, key.split("_"))) for key in mask_strategy]
    if t_max is None and l_max is None and h_max is None:
        t_max = max(t for t, _, _ in indices) + 1
        l_max = max(l for _, l, _ in indices) + 1  # noqa: E741
        h_max = max(h for _, _, h in indices) + 1
    else:
        assert t_max is not None and l_max is not None and h_max is not None, (
            "Either supply none of (t_max, l_max, h_max) to infer dimensions, "
            "or supply all three to fix the shape.")

    result: list[list[list[torch.Tensor | None]]] = [[[None for _ in range(h_max)] for _ in range(l_max)]
                                                     for _ in range(t_max)]
    for (t, l, h), value in zip(indices, mask_strategy.values(), strict=True):  # noqa: E741
        if 0 <= t < t_max and 0 <= l < l_max and 0 <= h < h_max:
            result[t][l][h] = value
    return result


def set_random_seed(seed: int) -> None:
    from fastvideo.platforms import current_platform
    current_platform.seed_everything(seed)


@lru_cache(maxsize=1)
def is_vsa_available() -> bool:
    return importlib.util.find_spec("fastvideo_kernel.ops") is not None


@lru_cache(maxsize=1)
def is_vmoba_available() -> bool:
    if importlib.util.find_spec("fastvideo_kernel.vmoba") is None:
        return False
    try:
        import flash_attn
        return flash_attn.__version__ >= "2.7.4"
    except Exception:
        return False


# adapted from: https://github.com/Wan-Video/Wan2.2/blob/main/wan/utils/utils.py
def masks_like(tensor, zero=False, generator=None, p=0.2) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    assert isinstance(tensor, list)
    out1 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]
    out2 = [torch.ones(u.shape, dtype=u.dtype, device=u.device) for u in tensor]

    if zero:
        for u, v in zip(out1, out2, strict=False):
            first_u, first_v = u[:, 0], v[:, 0]
            if generator is None:
                first_u.zero_()
                first_v.zero_()
            elif torch.rand(1, generator=generator, device=generator.device).item() < p:
                first_u.copy_(
                    torch.normal(mean=-3.5, std=0.5, size=(1, ), device=u.device,
                                 generator=generator).expand_as(first_u).exp())
                first_v.zero_()

    return out1, out2


# adapted from: https://github.com/Wan-Video/Wan2.2/blob/main/wan/utils/utils.py
def best_output_size(w, h, dw, dh, expected_area):
    ratio = w / h
    ow = (expected_area * ratio)**0.5
    oh = expected_area / ow

    # process width first
    ow1 = int(ow // dw * dw)
    oh1 = int(expected_area / ow1 // dh * dh)
    assert ow1 % dw == 0 and oh1 % dh == 0 and ow1 * oh1 <= expected_area
    ratio1 = ow1 / oh1

    # process height first
    oh2 = int(oh // dh * dh)
    ow2 = int(expected_area / oh2 // dw * dw)
    assert oh2 % dh == 0 and ow2 % dw == 0 and ow2 * oh2 <= expected_area
    ratio2 = ow2 / oh2

    if max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio):
        return ow1, oh1
    return ow2, oh2


def pixels_to_uint8(pixels: torch.Tensor) -> torch.Tensor:
    """Return decoded pixels, normalized floats in [0, 1] or already quantized uint8, as uint8 bytes.

    uint8 (which e.g. the MiniMax-H3 video decode stage returns) passes through untouched because scaling it by
    255 again would wrap modulo 256. Float pixels are clamped so VAE output slightly outside [0, 1] saturates.
    """
    if pixels.dtype == torch.uint8:
        return pixels
    return (pixels * 255).clamp_(0, 255).to(torch.uint8)


def save_decoded_latents_as_video(decoded_latents: list[torch.Tensor], output_path: str, fps: int):
    videos = rearrange(decoded_latents, "b c t h w -> t b c h w")
    frames = []
    for x in videos:
        x = make_grid(x, nrow=6).permute(1, 2, 0).squeeze(-1)
        frames.append((x * 255).numpy().astype(np.uint8))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    imageio.mimsave(output_path, frames, fps=fps, format="mp4")


def _format_bytes(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "N/A"
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def log_torch_cuda_memory(tag: str | None = None,
                          *,
                          log_fn: Callable[[str], None] | None = None,
                          log_file_path: str | os.PathLike[str] | None = "memory_trace.txt") -> None:
    """Log CUDA memory statistics via logger and append to a trace file."""

    prefix = f"[{tag}] " if tag else ""
    if not torch.cuda.is_available():
        message = f"{prefix}CUDA not available on this host."
    else:
        try:
            device_index = torch.cuda.current_device()
            device_name = torch.cuda.get_device_name(device_index)
            allocated = torch.cuda.memory_allocated(device_index)
            reserved = torch.cuda.memory_reserved(device_index)
            max_allocated = torch.cuda.max_memory_allocated(device_index)
            max_reserved = torch.cuda.max_memory_reserved(device_index)
            free_mem, total_mem = torch.cuda.mem_get_info(device_index)
        except Exception as exc:  # noqa: BLE001
            message = f"{prefix}Unable to query CUDA memory stats: {exc}"
        else:
            stats = [
                f"device={device_name} (index={device_index})",
                f"allocated={_format_bytes(allocated)}",
                f"reserved={_format_bytes(reserved)}",
                f"max_allocated={_format_bytes(max_allocated)}",
                f"max_reserved={_format_bytes(max_reserved)}",
                f"used={_format_bytes(total_mem - free_mem)}",
                f"free={_format_bytes(free_mem)}",
                f"total={_format_bytes(total_mem)}",
            ]
            message = f"{prefix}CUDA memory stats: {' | '.join(stats)}"

    (log_fn or logger.info)(message)
    _append_to_memory_trace(message, log_file_path)


def _append_to_memory_trace(message: str, log_file_path: str | os.PathLike[str] | None) -> None:
    if not log_file_path:
        return

    try:
        path = Path(log_file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as outfile:
            outfile.write(message + "\n")
    except Exception:  # noqa: BLE001
        # Avoid raising/logging recursively if writing to the file fails.
        pass


# TODO(xingyu): add adopted message for this
def get_ip() -> str:
    host_ip = envs.FASTVIDEO_HOST_IP.get()
    if host_ip:
        return host_ip

    # IP is not set, try to get it from the network interface: first ipv4, then ipv6
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # Doesn't need to be reachable
        return s.getsockname()[0]
    except Exception:
        pass

    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        # Google's public DNS server, see
        # https://developers.google.com/speed/public-dns/docs/using#addresses
        s.connect(("2001:4860:4860::8888", 80))  # Doesn't need to be reachable
        return s.getsockname()[0]
    except Exception:
        pass

    warnings.warn(
        "Failed to get the IP address, using 0.0.0.0 by default."
        "The value can be set by the environment variable FASTVIDEO_HOST_IP.",
        stacklevel=2)
    return "0.0.0.0"


def test_loopback_bind(address: str, family: socket.AddressFamily) -> bool:
    try:
        s = socket.socket(family, socket.SOCK_DGRAM)
        s.bind((address, 0))  # Port 0 = auto assign
        s.close()
        return True
    except OSError:
        return False


def get_loopback_ip() -> str:
    loopback_ip = envs.FASTVIDEO_LOOPBACK_IP.get()
    if loopback_ip:
        return loopback_ip

    for address, family in (("127.0.0.1", socket.AF_INET), ("::1", socket.AF_INET6)):
        if test_loopback_bind(address, family):
            return address
    raise RuntimeError("Neither 127.0.0.1 nor ::1 are bound to a local interface. "
                       "Set the FASTVIDEO_LOOPBACK_IP environment variable explicitly.")


def is_valid_ipv6_address(address: str) -> bool:
    try:
        ipaddress.IPv6Address(address)
        return True
    except ValueError:
        return False


def get_distributed_init_method(ip: str, port: int) -> str:
    return get_tcp_uri(ip, port)


def get_tcp_uri(ip: str, port: int) -> str:
    return f"tcp://[{ip}]:{port}" if is_valid_ipv6_address(ip) else f"tcp://{ip}:{port}"


def get_open_port(port: int | None = None) -> int:
    if port is not None:
        while True:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(("", port))
                    return port
            except OSError:
                port += 1  # Increment port number if already in use
                logger.info("Port %d is already in use, trying port %d", port - 1, port)
    # try ipv4
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]
    except OSError:
        # try ipv6
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]


def cuda_is_initialized() -> bool:
    """Check if CUDA is initialized."""
    return torch.cuda._is_compiled() and torch.cuda.is_initialized()


def xpu_is_initialized() -> bool:
    """Check if XPU is initialized."""
    return torch.xpu._is_compiled() and torch.xpu.is_initialized()


def force_spawn() -> None:
    if envs.FASTVIDEO_WORKER_MULTIPROC_METHOD.get() == "fork":
        logger.warning("We must use the `spawn` multiprocessing start method.")
        envs.FASTVIDEO_WORKER_MULTIPROC_METHOD.set("spawn")


def get_mp_context() -> BaseContext:
    """Get the multiprocessing context that FASTVIDEO_WORKER_MULTIPROC_METHOD selects, with fork replaced by spawn."""
    force_spawn()
    return multiprocessing.get_context(envs.FASTVIDEO_WORKER_MULTIPROC_METHOD.get())


# ANSI color codes
CYAN = '\033[1;36m'
RESET = '\033[0;0m'


def _add_prefix(file: TextIO, worker_name: str, pid: int) -> None:
    """Prepend each output line with process-specific prefix"""

    prefix = f"{CYAN}({worker_name} pid={pid}){RESET} "
    file_write = file.write

    def write_with_prefix(s: str):
        if not s:
            return
        if file.start_new_line:  # type: ignore[attr-defined]
            file_write(prefix)
        idx = 0
        while (next_idx := s.find('\n', idx)) != -1:
            next_idx += 1
            file_write(s[idx:next_idx])
            if next_idx == len(s):
                file.start_new_line = True  # type: ignore[attr-defined]
                return
            file_write(prefix)
            idx = next_idx
        file_write(s[idx:])
        file.start_new_line = False  # type: ignore[attr-defined]

    file.start_new_line = True  # type: ignore[attr-defined]
    file.write = write_with_prefix  # type: ignore[method-assign]


def decorate_logs(process_name: str | None = None) -> None:
    """
    Prefix each line written to stdout and stderr with the pid and `process_name`, which defaults to the current
    multiprocessing process name.
    """
    if process_name is None:
        process_name = get_mp_context().current_process().name
    pid = os.getpid()
    _add_prefix(sys.stdout, process_name, pid)
    _add_prefix(sys.stderr, process_name, pid)


def _probe_pin_memory() -> bool:
    from fastvideo.platforms import current_platform
    if current_platform.is_cpu() or current_platform.is_mps() or current_platform.is_npu():
        return False

    try:
        if torch.cuda.is_available():
            torch.cuda.current_device()
        _ = torch.empty(1024, device="cpu").pin_memory()
        _ = torch.empty(1024, device="cpu", pin_memory=True)
    except Exception as exc:
        logger.warning("Pinned memory is unavailable: %s", exc)
        return False

    return True


@cache
def _cached_pin_memory_available(pid: int) -> bool:
    return _probe_pin_memory()


def is_pin_memory_available() -> bool:
    return _cached_pin_memory_available(os.getpid())


def build_parser(pipeline_class: str | None = None, pipeline_module: str | None = None) -> FlexibleArgumentParser:
    """Build the training-runner CLI parser.

    When ``pipeline_class``/``pipeline_module`` are given they become optional defaults,
    so the deprecated per-pipeline ``__main__`` blocks keep working without the flags.
    """
    from fastvideo.fastvideo_args import FastVideoArgs, TrainingArgs

    parser = FlexibleArgumentParser()
    parser.add_argument("--pipeline-class",
                        type=str,
                        required=pipeline_class is None,
                        default=pipeline_class,
                        help="Name of the pipeline class to run, e.g., WanTrainingPipeline")
    parser.add_argument("--pipeline-module",
                        type=str,
                        required=pipeline_module is None,
                        default=pipeline_module,
                        help="Module containing the pipeline class, e.g., fastvideo.training.wan_training_pipeline")
    parser = TrainingArgs.add_cli_args(parser)
    parser = FastVideoArgs.add_cli_args(parser)
    return parser


def allocate_cpu_tensor_with_pin_fallback(
    size: tuple[int, ...] | torch.Size,
    *,
    dtype: torch.dtype | None = None,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Allocate a CPU tensor, retrying pageable memory if pinning fails.

    ``is_pin_memory_available`` only runs a small capability probe. Large decoded-video buffers can still exhaust
    the CUDA host allocator after it succeeds, especially on unified-memory systems, so pinning is a preference.
    """
    kwargs: dict[str, object] = {"device": "cpu"}
    if dtype is not None:
        kwargs["dtype"] = dtype

    if not pin_memory or not is_pin_memory_available():
        return torch.empty(size, **kwargs)

    try:
        return torch.empty(size, pin_memory=True, **kwargs)
    except RuntimeError as exc:
        logger.warning(
            "Pinned CPU allocation failed for shape %s; retrying with pageable memory: %s",
            tuple(size),
            exc,
        )
        return torch.empty(size, **kwargs)
