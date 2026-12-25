# SPDX-License-Identifier: Apache-2.0
# Inspired by SGLang: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/server_args.py
# compile ported from hao-ai-lab/FastVideo#1718. Applied by the loader
"""The arguments of FastVideo Inference."""
import argparse
import dataclasses
import json
import math
import os
from contextlib import contextmanager
from dataclasses import field
from enum import Enum
from typing import Any, TYPE_CHECKING

from fastvideo.configs.configs import PreprocessConfig
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.configs.pipelines.minimax_h3_token_reduction import MiniMaxH3TokenReductionSchedule
from fastvideo.configs.utils import clean_cli_args
from fastvideo.layers.quantization import QUANTIZATION_METHODS, QuantizationMethods
from fastvideo.logger import init_logger
from fastvideo.utils import FlexibleArgumentParser, StoreBoolean

if TYPE_CHECKING:
    from ray.runtime_env import RuntimeEnv
    from ray.util.placement_group import PlacementGroup
else:
    RuntimeEnv = Any
    PlacementGroup = Any

logger = init_logger(__name__)

# Offload flags that trade device memory for host memory. All of them are a loss
# on a device where the two are the same physical pool. Keeping the policy
# centralized lets every loader and stage share one worker-local decision.
UNIFIED_MEMORY_OFFLOAD_FLAGS = (
    "dit_layerwise_offload",
    "dit_cpu_offload",
    "text_encoder_cpu_offload",
    "image_encoder_cpu_offload",
    "vae_cpu_offload",
)


class ExecutionMode(str, Enum):
    """Pipeline modes. Inherits from str to allow string comparison for backward compatibility."""

    INFERENCE = "inference"
    PREPROCESS = "preprocess"
    FINETUNING = "finetuning"
    DISTILLATION = "distillation"

    @classmethod
    def from_string(cls, value: str) -> "ExecutionMode":
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(f"Invalid mode: {value}. Must be one of: {', '.join([m.value for m in cls])}") from None

    @classmethod
    def choices(cls) -> list[str]:
        return [mode.value for mode in cls]


class WorkloadType(str, Enum):
    """Workload types. Inherits from str to allow string comparison for backward compatibility."""

    I2V = "i2v"  # Image to Video
    T2V = "t2v"  # Text to Video
    T2I = "t2i"  # Text to Image
    I2I = "i2i"  # Image to Image
    V2A = "v2a"  # Video to Audio
    T2A = "t2a"  # Text to Audio

    @classmethod
    def from_string(cls, value: str) -> "WorkloadType":
        try:
            return cls(value.lower())
        except ValueError:
            raise ValueError(
                f"Invalid workload type: {value}. Must be one of: {', '.join([m.value for m in cls])}") from None

    @classmethod
    def choices(cls) -> list[str]:
        return [workload.value for workload in cls]


def probe_h3_attention_heads(model_path: str) -> int | None:
    """Read the DiT attention head count from the checkpoint's config.json.

    The encoder-split SP validation needs it before any model is built (transformer_ref is Ref2VA's). Returns None
    for Hub ids or unreadable configs, which leaves the divisibility check to the DiT's own __init__.
    """
    for sub in ("transformer", "transformer_ref"):
        cfg = os.path.join(model_path or "", sub, "config.json")
        try:
            if os.path.isfile(cfg):
                with open(cfg, encoding="utf-8") as f:
                    heads = json.load(f).get("num_attention_heads")
                if isinstance(heads, int) and heads > 0:
                    return heads
        except (OSError, ValueError):
            continue
    return None


def h3_split_sp_error(heads: int, denoise_size: int, world_size: int, unit: str = "workers") -> str:
    """Message for an illegal encoder/denoise split.

    ``world_size`` and the legal counts are expressed in ``unit``: "workers" once
    the Ray executor has resolved placement, "nodes" for the node-count fallback.
    """
    legal = [n for n in range(1, world_size) if heads % (world_size - n) == 0]
    if unit == "nodes":
        hint = f"valid --h3-encoder-nodes values are {legal}."
    else:
        hint = f"valid encoder-worker counts are {legal}; --h3-encoder-nodes counts nodes."
    return ("MiniMax-H3 encoder split: the denoise group runs sequence parallelism, so its size must divide "
            f"the DiT attention head count ({heads}), got denoise_size={denoise_size}. With {world_size} {unit}, "
            f"{hint}")


def _cli_value(args: argparse.Namespace, f: dataclasses.Field, default: Any) -> Any:
    """The parsed CLI value of a FastVideoArgs field, or its default factory's value or ``default`` without one."""
    if hasattr(args, f.name):
        value = getattr(args, f.name)
    else:
        value = default if f.default_factory is dataclasses.MISSING else f.default_factory()
    if isinstance(value, str) and f.name in ("mode", "workload_type"):
        return (ExecutionMode if f.name == "mode" else WorkloadType).from_string(value)
    return value


@dataclasses.dataclass
class FastVideoArgs:
    model_path: str

    mode: ExecutionMode = ExecutionMode.INFERENCE

    workload_type: WorkloadType = WorkloadType.T2V

    distributed_executor_backend: str = "mp"

    # Create multiprocessing streaming IPC queues at worker spawn. Standard
    # VideoGenerator inference does not use them; StreamingVideoGenerator sets
    # this True before the executor starts workers.
    enable_streaming_ipc_queues: bool = False

    ray_placement_group: PlacementGroup | None = None
    ray_runtime_env: RuntimeEnv | None = None

    inference_mode: bool = True  # if False == training mode

    trust_remote_code: bool = False
    revision: str | None = None

    num_gpus: int = 1
    tp_size: int = -1
    sp_size: int = -1
    hsdp_replicate_dim: int = 1
    hsdp_shard_dim: int = -1
    dist_timeout: int | None = None  # torch.distributed timeout in seconds

    pipeline_config: PipelineConfig = field(default_factory=PipelineConfig)
    preprocess_config: PreprocessConfig | None = None

    # (Wenxuan) prefer to keep it here instead of in pipeline config to not make it complicated.
    lora_path: str | None = None
    lora_nickname: str = "default"  # for swapping adapters in the pipeline
    lora_strength: float = 1.0
    # can restrict layers to adapt, e.g. ["q_proj"]
    # Will adapt only q, k, v, o by default.
    lora_target_modules: list[str] | None = None

    output_type: str = "pil"

    # The attention backend requested for this run, applied per component at
    # load time; a role-level request (the train stack's per-role
    # attention_backend) overrides it. When unset, __post_init__ reads
    # FASTVIDEO_ATTENTION_BACKEND once into it, so the loader never consults the
    # environment. None: per-layer defaults, then platform auto-selection.
    attention_backend: str | None = None

    dit_cpu_offload: bool = True
    use_fsdp_inference: bool = False
    dit_layerwise_offload: bool = True
    text_encoder_cpu_offload: bool = True
    image_encoder_cpu_offload: bool = True
    vae_cpu_offload: bool = True
    pin_cpu_memory: bool = True

    # MiniMax-H3 inference load order. ``None`` (auto) defers DiT/VAE load until
    # after the Qwen3-VL encoder is released, but only on unified-memory
    # devices (GB10 / Spark). Discrete GPUs keep the encoder resident so a
    # later ``generate()`` on the same worker can re-encode. Explicit True /
    # False overrides the probe. Training never defers.
    h3_sequential_load: bool | None = None

    # MiniMax-H3 component-level pipeline parallel (Ray backend only): the first
    # ``h3_encoder_nodes`` nodes run only the Qwen3-VL condition stages and
    # NCCL-broadcast ``prompt_embeds``; the remaining ranks load only DiT + VAEs
    # and form the sequence-parallel group of size ``num_gpus -
    # h3_encoder_workers``. 720p needs this on 128 GiB GB10 boxes. ``None`` folds
    # FASTVIDEO_H3_ENCODER_SPLIT; the Ray executor stamps ``h3_encoder_workers``
    # once placement is known.
    h3_encoder_split: bool | None = None
    h3_encoder_nodes: int = -1
    h3_encoder_workers: int = 0

    # MiniMax-H3 video reconstruction. ``h3-vae`` is the full ViT decoder.
    # ``taeh3`` is Ollin Boer Bohan's tiny preview decoder; it changes quality
    # and is opt-in. T2VA with TAEH3 does not need the video VAE weights.
    video_decode_backend: str = "h3-vae"
    taeh3_checkpoint: str | None = None
    taeh3_chunk_size: int = 5
    # Exported NVFP4 MiniMax-H3 decoder file (decoder-nvfp4.safetensors or decoder.safetensors) that replaces
    # the VAE decoder at load. Overrides FASTVIDEO_H3_VAE_NVFP4_DECODER. Needs Blackwell FP4 hardware.
    h3_vae_nvfp4_decoder: str | None = None
    # Quantize the loaded dense decoder in memory, preserving its full depth and original weights file.
    # Mutually exclusive with an exported NVFP4 decoder; skips the INT8 overlay and uses BF16 decode autocast.
    h3_vae_nvfp4_quantize_dense: bool = False

    # Load each heavy component on first use and free it once the last stage
    # that holds it has run, so peak memory is the largest overlapping set
    # rather than the sum of all components. ``None`` (auto) turns this on for
    # unified-memory devices (GB10 / Spark) after the worker binds its device;
    # explicit True / False overrides the probe.
    # A released component is re-read from disk on the next generation, which
    # trades per-request latency for headroom. Inference only; training keeps
    # every component resident.
    lazy_module_load: bool | None = None

    # Sequence-parallel MiniMax-H3 VAE (opt-in). With SP > 1 the video VAE's
    # temporal chunks (decode) and clips (reference encode) are round-robined
    # across the sequence-parallel ranks and reassembled bit-exactly on the
    # group's first rank. ``__post_init__`` folds the FASTVIDEO_VAE_PARALLEL_*
    # env vars into these fields; the strategy is the chunk-transport collective
    # ("gather" or "all_gather").
    vae_parallel_decode: bool = False
    vae_parallel_encode: bool = False
    vae_parallel_decode_strategy: str | None = None

    # ``enable_torch_compile`` covers the DiT path (transformer,
    # transformer_2, and the LTX-2 stage-2 transformer_refine).
    # Per-component flags below let callers compile additional submodules
    # independently; ``False`` leaves the component eager.
    enable_torch_compile: bool = False
    # Regional fullgraph compile of repeated blocks (modular fastvideo/train
    # stack). False preserves the legacy whole-model torch.compile semantics
    # for fastvideo/training recipes; the modular moduleloader sets it True.
    regional_compile: bool = False
    enable_torch_compile_text_encoder: bool = False
    enable_torch_compile_vae: bool = False
    enable_torch_compile_audio_vae: bool = False
    # ``torch_compile_kwargs`` is the master kwargs dict (applied to every
    # compiled submodule unless a per-component dict below is non-empty,
    # in which case the per-component dict overrides entirely — matching
    # the FastVideo-internal precedent).
    torch_compile_kwargs: dict[str, Any] = field(default_factory=dict)
    torch_compile_kwargs_dit: dict[str, Any] = field(default_factory=dict)
    torch_compile_kwargs_text_encoder: dict[str, Any] = field(default_factory=dict)
    torch_compile_kwargs_vae: dict[str, Any] = field(default_factory=dict)
    torch_compile_kwargs_audio_vae: dict[str, Any] = field(default_factory=dict)
    # Regional (per-transformer-block) fullgraph torch.compile of the DiT at
    # inference (see hao-ai-lab/FastVideo#1718 for the training side). The loader
    # injects fullgraph=True and inductor options {emulate_precision_casts: True}.
    # MiniMax-H3 VSA is supported only by its compile-safe ptx_blackwell tile-64
    # inference route; other VSA routes degrade the transformer to eager with one
    # warning. Opt-in via FASTVIDEO_INFERENCE_TORCH_COMPILE=1 (folded in
    # __post_init__) or PipelineSelection.experimental
    # {"inference_torch_compile": true}. Distinct from ``enable_torch_compile``,
    # which keeps the pipeline-level compile semantics.
    inference_torch_compile: bool = False

    h3_vsa_fp4: dict[str, Any] = field(default_factory=dict)
    # Training-free horizontal pairing of MiniMax-H3's generated-video tokens in
    # the middle DiT blocks (antirez/h3.c --token-reduction). Keys: enabled,
    # blocks [BEGIN, END], early [STEPS, END], update_scale. See
    # fastvideo/configs/pipelines/minimax_h3_token_reduction.py.
    h3_token_reduction: dict[str, Any] = field(default_factory=dict)

    disable_autocast: bool = False

    # VSA parameters. None means unset: __post_init__ fills the checkpoint's
    # trained value when the checkpoint fixes one, else 0.0 and 256.
    VSA_sparsity: float | None = None  # inference/validation sparsity
    VSA_tile_size: int | None = None  # VSA-H3 tokens per tile (256, 128, 64); 128 = ptx_blackwell only

    moba_config_path: str | None = None
    moba_config: dict[str, Any] = field(default_factory=dict)

    master_port: int | None = None

    enable_stage_verification: bool = True

    prompt_txt: str | None = None

    ltx2_vae_tiling: bool | None = None
    ltx2_vae_spatial_tile_size_in_pixels: int | None = None
    ltx2_vae_spatial_tile_overlap_in_pixels: int | None = None
    ltx2_vae_temporal_tile_size_in_frames: int | None = None
    ltx2_vae_temporal_tile_overlap_in_frames: int | None = None
    ltx2_initial_latent_path: str | None = None
    ltx2_audio_latent_path: str | None = None
    # Generic stage-2 refine surface (preferred user-facing API); the
    # ltx2_refine_* fields below remain the runtime carriers. ``None`` falls back
    # to the model_index.json default and/or the ltx2_refine_* value.
    refine_enabled: bool | None = None
    refine_upsampler_path: str | None = None
    refine_transformer_path: str | None = None
    refine_lora_path: str | None = None
    refine_num_inference_steps: int | None = None
    refine_guidance_scale: float | None = None
    refine_add_noise: bool | None = None
    refine_noise_path: str | None = None
    refine_audio_noise_path: str | None = None
    # LTX-2 stage-2 spatial refinement (the SR pipeline): the transformer runs at
    # half resolution, the LTX2 latent upsampler upsamples the latents, then a
    # short stage-2 distilled denoising pass refines them.
    ltx2_refine_enabled: bool = False
    ltx2_refine_upsampler_path: str | None = None
    ltx2_refine_transformer_path: str | None = None
    ltx2_refine_lora_path: str | None = None
    ltx2_refine_num_inference_steps: int = 3
    ltx2_refine_guidance_scale: float = 1.0
    ltx2_refine_add_noise: bool = True
    ltx2_refine_noise_path: str | None = None
    ltx2_refine_audio_noise_path: str | None = None
    ltx2_legacy_native_noise_order: bool = False
    ltx2_use_distilled_sigmas: bool = True

    # model paths for correct deallocation
    model_paths: dict[str, str] = field(default_factory=dict)
    model_loaded: dict[str, bool] = field(default_factory=lambda: {"transformer": True, "vae": True, "upsampler": True})

    override_text_encoder_safetensors: str | None = None  # path to safetensors file for text encoder override
    override_text_encoder_quant: QuantizationMethods = None
    # Transformer quantization: a registry name, or the ``QuantizationConfig`` that
    # the typed API's compat layer resolves ``engine.quantization.transformer_quant``
    # to. ``__post_init__`` pins it on ``pipeline_config.dit_config.quant_config``
    # for the loader; a value the caller already set there wins.
    transformer_quant: Any | None = None

    override_transformer_cls_name: str | None = None
    init_weights_from_safetensors: str = ""  # path to safetensors file for initial weight loading
    init_weights_from_safetensors_2: str = ""  # path to safetensors file for initial weight loading for transformer_2

    override_pipeline_cls_name: str | None = None

    # MoE parameters used by Wan2.2
    boundary_ratio: float | None = 0.875

    @property
    def training_mode(self) -> bool:
        return not self.inference_mode

    @property
    def is_output_rank(self) -> bool:
        """Whether this process may materialize user-facing outputs.

        Runtime state assigned by an SPMD executor, deliberately not a dataclass field: serialization and typed
        config parsing ignore it.
        """
        return getattr(self, "_is_output_rank", True)

    @is_output_rank.setter
    def is_output_rank(self, value: bool) -> None:
        self._is_output_rank = bool(value)

    def __post_init__(self):
        if not math.isfinite(self.lora_strength):
            raise ValueError(f"lora_strength must be finite, got {self.lora_strength}")
        if self.moba_config_path:
            try:
                with open(self.moba_config_path) as f:
                    self.moba_config = json.load(f)
                logger.info("Loaded V-MoBA config from %s", self.moba_config_path)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                logger.error("Failed to load V-MoBA config from %s: %s", self.moba_config_path, e)
                raise
        self._apply_ltx2_vae_overrides()
        self._resolve_refine_args()
        import fastvideo.envs as envs
        if self.transformer_quant is None and envs.FASTVIDEO_H3_MXFP8.get():
            # Approximate-tier MXFP8 FFN: opt in via env; an explicit
            # transformer_quant (CLI/API/config) still wins.
            self.transformer_quant = "MXFP8"
        self._apply_transformer_quant()
        # Environment variables are folded once into the typed fields, so the loader never consults the environment.
        if not self.inference_torch_compile and envs.FASTVIDEO_INFERENCE_TORCH_COMPILE.get():
            self.inference_torch_compile = True
        if self.attention_backend is not None:
            # Fail fast on typos instead of silently auto-selecting later.
            from fastvideo.attention.selector import coerce_attn_backend
            coerce_attn_backend(self.attention_backend)
        else:
            # The env var keeps its historically permissive parse: an unknown name falls through to automatic
            # selection rather than raising.
            from fastvideo.attention.selector import backend_name_to_enum
            env_backend = envs.FASTVIDEO_ATTENTION_BACKEND.get()
            if env_backend is not None and backend_name_to_enum(env_backend) is not None:
                self.attention_backend = env_backend
        bool_keys = ("enabled", "two_level_p", "smooth_k", "sp_pooled_key_mean", "sp_projection_overlap",
                     "sp_direct_keys", "sp_input_gather")
        allowed_fp4 = {*bool_keys, "prefix_precision", "sp_head_chunks"}
        if not isinstance(self.h3_vsa_fp4, dict) or self.h3_vsa_fp4.keys() - allowed_fp4:
            raise ValueError(f"h3_vsa_fp4 must be a mapping with keys from {sorted(allowed_fp4)}")
        for key in bool_keys:
            if key in self.h3_vsa_fp4 and not isinstance(self.h3_vsa_fp4[key], bool):
                raise ValueError(f"h3_vsa_fp4.{key} must be a boolean")
        head_chunks = self.h3_vsa_fp4.get("sp_head_chunks", 1)
        if type(head_chunks) is not int or head_chunks < 1:
            raise ValueError("h3_vsa_fp4.sp_head_chunks must be a positive integer")
        if self.h3_vsa_fp4.get("prefix_precision", "") not in ("", "fp8", "bf16"):
            raise ValueError("h3_vsa_fp4.prefix_precision must be empty, fp8 or bf16")
        if self.h3_vsa_fp4.get("enabled") and (self.inference_torch_compile or self.enable_torch_compile):
            raise ValueError("h3_vsa_fp4 requires eager DiT inference; disable DiT torch.compile")
        # The DiT depth is checked against the checkpoint's own config when the transformer loads.
        MiniMaxH3TokenReductionSchedule.from_options(self.h3_token_reduction)
        self._fold_vae_parallel_env()
        self._fold_h3_encoder_split_env()
        # Runs after FASTVIDEO_ATTENTION_BACKEND is copied into attention_backend,
        # so a backend chosen by that env var counts as the run's request.
        self.pipeline_config.resolve_checkpoint_settings(self)
        if self.VSA_sparsity is None:
            self.VSA_sparsity = 0.0
        if self.VSA_tile_size is None:
            self.VSA_tile_size = 256
        envs.warn_deprecated_variables()
        self.check_fastvideo_args()

    def _fold_h3_encoder_split_env(self) -> None:
        """Parse-once adapters for the MiniMax-H3 encoder-split env vars."""
        import fastvideo.envs as envs

        if self.h3_encoder_split is None:
            self.h3_encoder_split = envs.FASTVIDEO_H3_ENCODER_SPLIT.get()
        if self.h3_encoder_nodes < 0:
            self.h3_encoder_nodes = max(1, envs.FASTVIDEO_H3_ENCODER_NODES.get())
        # 0 means "unset" (the env default is 1) and is only meaningful while the split is off.
        self.h3_encoder_nodes = max(1 if self.h3_encoder_split else 0, self.h3_encoder_nodes)

    def _fold_vae_parallel_env(self) -> None:
        """Parse-once adapters for the sequence-parallel VAE env vars."""
        import fastvideo.envs as envs

        # Mirrors fastvideo.models.vaes.minimax_h3_parallel.DECODE_GATHER_STRATEGIES /
        # DEFAULT_DECODE_GATHER_STRATEGY (kept literal here so constructing args
        # never imports model modules; a unit test pins the two in sync).
        strategies = ("gather", "all_gather")
        if not self.vae_parallel_decode and envs.FASTVIDEO_VAE_PARALLEL_DECODE.get():
            self.vae_parallel_decode = True
        if not self.vae_parallel_encode and envs.FASTVIDEO_VAE_PARALLEL_ENCODE.get():
            self.vae_parallel_encode = True
        if self.vae_parallel_decode_strategy is None:
            self.vae_parallel_decode_strategy = envs.FASTVIDEO_VAE_PARALLEL_DECODE_STRATEGY.get() or "gather"
        if self.vae_parallel_decode_strategy not in strategies:
            raise ValueError(f"vae_parallel_decode_strategy must be one of {strategies}, "
                             f"got {self.vae_parallel_decode_strategy!r}.")

    def _apply_transformer_quant(self) -> None:
        """Pin ``transformer_quant`` onto ``dit_config`` before the loader constructs the DiT, whose linear layers
        attach their quant_method during ``__init__``."""
        if self.transformer_quant is None or self.pipeline_config is None:
            return
        dit_config = getattr(self.pipeline_config, "dit_config", None)
        if dit_config is None:
            return
        # Resolve a registry name (e.g. "nvfp4_qat_train" from the CLI) to a QuantizationConfig instance.
        tq = self.transformer_quant
        if isinstance(tq, str):
            from fastvideo.layers.quantization import get_quantization_config
            tq = get_quantization_config(tq)()
        # A quant_config that the caller already set explicitly on dit_config wins.
        if getattr(dit_config, "quant_config", None) is None:
            dit_config.quant_config = tq

    def _resolve_refine_args(self) -> None:
        """Map generic refine_* args to LTX-2-specific refine fields."""
        for name in ("enabled", "upsampler_path", "transformer_path", "lora_path", "num_inference_steps",
                     "guidance_scale", "add_noise", "noise_path", "audio_noise_path"):
            value = getattr(self, f"refine_{name}")
            if value is not None:
                setattr(self, f"ltx2_refine_{name}", value)

    def _apply_ltx2_vae_overrides(self) -> None:
        if self.pipeline_config is None:
            return
        vae_config = self.pipeline_config.vae_config
        # Each FastVideoArgs.ltx2_vae_<name> overrides vae_config.ltx2_<name>.
        tile_names = ("spatial_tile_size_in_pixels", "spatial_tile_overlap_in_pixels", "temporal_tile_size_in_frames",
                      "temporal_tile_overlap_in_frames")
        overrides = {name: getattr(self, f"ltx2_vae_{name}") for name in tile_names}
        overrides = {name: value for name, value in overrides.items() if value is not None}
        if hasattr(self.pipeline_config, "vae_tiling"):
            if self.ltx2_vae_tiling is not None:
                self.pipeline_config.vae_tiling = self.ltx2_vae_tiling
            elif overrides:
                self.pipeline_config.vae_tiling = True
        for name, value in overrides.items():
            if hasattr(vae_config, f"ltx2_{name}"):
                setattr(vae_config, f"ltx2_{name}", value)

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        cls = FastVideoArgs
        parser.add_argument("--model-path",
                            type=str,
                            help="The path of the model weights. This can be a local folder or a Hugging Face repo "
                            "ID.")
        parser.add_argument("--mode",
                            type=str,
                            choices=ExecutionMode.choices(),
                            default=cls.mode.value,
                            help="The mode to run FastVideo")
        parser.add_argument("--workload-type",
                            type=str,
                            choices=WorkloadType.choices(),
                            default=cls.workload_type.value,
                            help="The workload type")
        parser.add_argument("--distributed-executor-backend",
                            type=str,
                            choices=["mp", "uni", "ray", "external_launcher"],
                            default=cls.distributed_executor_backend,
                            help="Executor backend: mp (multiprocess; in-process when num_gpus=1), uni (always "
                            "in-process, num_gpus=1), ray, or external_launcher (one SPMD worker per torchrun/srun "
                            "process, offline generation only; FASTVIDEO_EXTERNAL_LAUNCHER=1 also selects it for mp).")
        parser.add_argument("--inference-mode",
                            action=StoreBoolean,
                            default=cls.inference_mode,
                            help="Whether to use inference mode")
        parser.add_argument("--trust-remote-code",
                            action=StoreBoolean,
                            default=cls.trust_remote_code,
                            help="Trust remote code when loading HuggingFace models")
        parser.add_argument("--revision",
                            type=str,
                            default=cls.revision,
                            help="The specific model version to use (can be a branch name, tag name, or commit id)")
        parser.add_argument("--num-gpus", type=int, default=cls.num_gpus, help="The number of GPUs to use.")
        parser.add_argument("--tp-size", type=int, default=cls.tp_size, help="The tensor parallelism size.")
        parser.add_argument("--sp-size", type=int, default=cls.sp_size, help="The sequence parallelism size.")
        parser.add_argument("--hsdp-replicate-dim",
                            type=int,
                            default=cls.hsdp_replicate_dim,
                            help="The data parallelism size.")
        parser.add_argument("--hsdp-shard-dim",
                            type=int,
                            default=cls.hsdp_shard_dim,
                            help="The data parallelism shards.")
        parser.add_argument("--dist-timeout",
                            type=int,
                            default=cls.dist_timeout,
                            help="Set the torch.distributed process-group timeout in seconds.")
        parser.add_argument("--output-type",
                            type=str,
                            default=cls.output_type,
                            choices=["pil"],
                            help="Output type for the generated video")
        parser.add_argument("--attention-backend",
                            type=str,
                            default=cls.attention_backend,
                            help="Default attention backend request (e.g. FLASH_ATTN, TORCH_SDPA, SAGE_ATTN). "
                            "Applied per component at load time; component/role-level requests override it. Unset: "
                            "FASTVIDEO_ATTENTION_BACKEND env var, then per-layer defaults, then automatic selection.")
        parser.add_argument("--prompt-txt",
                            type=str,
                            default=cls.prompt_txt,
                            help="Path to a text file containing prompts (one per line) for batch processing")
        parser.add_argument("--ltx2-vae-tiling",
                            action=StoreBoolean,
                            default=cls.ltx2_vae_tiling,
                            help="Enable LTX-2 VAE tiling overrides.")
        parser.add_argument("--ltx2-vae-spatial-tile-size-in-pixels",
                            type=int,
                            default=cls.ltx2_vae_spatial_tile_size_in_pixels,
                            help="LTX-2 VAE spatial tile size in pixels.")
        parser.add_argument("--ltx2-vae-spatial-tile-overlap-in-pixels",
                            type=int,
                            default=cls.ltx2_vae_spatial_tile_overlap_in_pixels,
                            help="LTX-2 VAE spatial tile overlap in pixels.")
        parser.add_argument("--ltx2-vae-temporal-tile-size-in-frames",
                            type=int,
                            default=cls.ltx2_vae_temporal_tile_size_in_frames,
                            help="LTX-2 VAE temporal tile size in frames.")
        parser.add_argument("--ltx2-vae-temporal-tile-overlap-in-frames",
                            type=int,
                            default=cls.ltx2_vae_temporal_tile_overlap_in_frames,
                            help="LTX-2 VAE temporal tile overlap in frames.")
        parser.add_argument("--ltx2-initial-latent-path",
                            type=str,
                            default=cls.ltx2_initial_latent_path,
                            help="Path to load/save a precomputed LTX-2 initial latent.")
        parser.add_argument("--lora-path",
                            type=str,
                            default=cls.lora_path,
                            help="Path to a LoRA adapter (directory or HF repo id). If set, LoRA will be applied at "
                            "inference.")
        parser.add_argument("--lora-nickname",
                            type=str,
                            default=cls.lora_nickname,
                            help="Nickname to refer to the loaded LoRA adapter (useful for swapping).")
        parser.add_argument("--lora-strength",
                            type=float,
                            default=cls.lora_strength,
                            help="Scale applied to every part of the inference LoRA adapter (default: 1.0).")
        parser.add_argument("--lora-target-modules",
                            nargs="+",
                            type=str,
                            default=cls.lora_target_modules,
                            help="Optional list of module name substrings to restrict LoRA injection (e.g. q_proj "
                            "k_proj v_proj).")
        parser.add_argument("--enable-torch-compile",
                            action=StoreBoolean,
                            default=cls.enable_torch_compile,
                            help="Use torch.compile to speed up DiT inference.However, will likely cause precision "
                            "drifts. See (https://github.com/pytorch/pytorch/issues/145213)")
        parser.add_argument("--torch-compile-kwargs",
                            type=str,
                            help="JSON string of kwargs to pass to torch.compile. Example: "
                            "'{\"backend\":\"inductor\",\"mode\":\"reduce-overhead\"}'. Note: the modular "
                            "fastvideo/train stack uses regional fullgraph compile, which rejects 'mode' (it injects "
                            "inductor options); express mode effects via 'options' there.")
        parser.add_argument("--inference-torch-compile",
                            action=StoreBoolean,
                            default=cls.inference_torch_compile,
                            help="Regional fullgraph torch.compile of each DiT transformer block at inference (port "
                            "of the #1718 training-side regional compile). The loader injects fullgraph=True and "
                            "inductor options {emulate_precision_casts: true}; non-traceable attention backends "
                            "(VSA) degrade to eager with one warning. FASTVIDEO_INFERENCE_TORCH_COMPILE=1 is "
                            "equivalent.")
        parser.add_argument("--dit-cpu-offload",
                            action=StoreBoolean,
                            help="Use CPU offload for DiT inference. Enable if run out of memory with FSDP.")
        parser.add_argument("--dit-layerwise-offload",
                            action=StoreBoolean,
                            help="Enable layerwise CPU offload with async H2D prefetch overlap.")
        parser.add_argument("--use-fsdp-inference",
                            action=StoreBoolean,
                            help="Use FSDP for inference by sharding the model weights. FSDP helps reduce GPU memory "
                            "usage but may introduce weight transfer overhead depending on the specific setup. "
                            "Enable if run out of memory.")
        parser.add_argument("--text-encoder-cpu-offload",
                            action=StoreBoolean,
                            help="Use CPU offload for text encoder. Enable if run out of memory.")
        parser.add_argument("--image-encoder-cpu-offload",
                            action=StoreBoolean,
                            help="Use CPU offload for image encoder. Enable if run out of memory.")
        parser.add_argument("--vae-cpu-offload",
                            action=StoreBoolean,
                            help="Use CPU offload for VAE. Enable if run out of memory.")
        parser.add_argument("--lazy-module-load",
                            action=argparse.BooleanOptionalAction,
                            default=None,
                            help="Load each heavy component on first use and free it after the last stage that needs "
                            "it, so peak memory is the largest overlapping set of components instead of their sum. "
                            "Omit for auto (on for unified-memory devices such as GB10; off on discrete GPUs). Pass "
                            "--no-lazy-module-load to keep every component resident.")
        parser.add_argument("--pin-cpu-memory",
                            action=StoreBoolean,
                            help='Pin memory for CPU offload. Only added as a temp workaround if it throws "CUDA '
                            'error: invalid argument". Should be enabled in almost all cases')
        parser.add_argument("--h3-sequential-load",
                            action=argparse.BooleanOptionalAction,
                            default=None,
                            help="MiniMax-H3: encode with Qwen3-VL, release that encoder, then load DiT and VAEs. "
                            "Omit for auto (on for unified-memory devices such as GB10; off on discrete GPUs). Pass "
                            "--no-h3-sequential-load to keep the encoder resident for later generate() calls.")
        parser.add_argument("--h3-encoder-split",
                            action=argparse.BooleanOptionalAction,
                            default=None,
                            help="MiniMax-H3: dedicate the first --h3-encoder-nodes nodes to the Qwen3-VL encoder "
                            "and run the DiT on the remaining ranks. Requires distributed_executor_backend='ray'. "
                            "Omit to fold FASTVIDEO_H3_ENCODER_SPLIT.")
        parser.add_argument("--h3-encoder-nodes",
                            type=int,
                            default=cls.h3_encoder_nodes,
                            help="MiniMax-H3 encoder split: nodes (not GPUs) reserved for the text encoder; default "
                            "1.")
        parser.add_argument("--video-decode-backend",
                            type=str,
                            choices=("h3-vae", "taeh3"),
                            default=cls.video_decode_backend,
                            help="MiniMax-H3 video decoder. taeh3 is a fast approximate preview decoder; h3-vae is "
                            "the full VAE.")
        parser.add_argument("--taeh3-checkpoint",
                            type=str,
                            help="Local taeh3.safetensors path. Unset downloads the pinned upstream weights into the "
                            "cache.")
        parser.add_argument("--taeh3-chunk-size",
                            type=int,
                            default=cls.taeh3_chunk_size,
                            help="TAEH3 latent frames per execution chunk.")
        parser.add_argument("--vae-parallel-decode",
                            action=StoreBoolean,
                            help="With sequence parallelism, round-robin MiniMax-H3 VAE decode chunks across the SP "
                            "ranks and reassemble bit-exactly on the output rank (default: serial decode on the "
                            "output rank)")
        parser.add_argument("--vae-parallel-encode",
                            action=StoreBoolean,
                            help="With sequence parallelism, round-robin MiniMax-H3 reference-video VAE encode clips "
                            "across the SP ranks; every rank keeps the identical full encoding (default: serial "
                            "encode on every rank)")
        parser.add_argument("--disable-autocast",
                            action=StoreBoolean,
                            help="Disable autocast for denoising loop and vae decoding in pipeline sampling")
        parser.add_argument("--VSA-sparsity",
                            type=float,
                            default=cls.VSA_sparsity,
                            help="Validation sparsity for VSA (default: the checkpoint's trained value, else 0.0)")
        parser.add_argument("--VSA-tile-size",
                            type=int,
                            default=cls.VSA_tile_size,
                            help="VSA-H3 tile size in tokens (256, 128 or 64; default: the checkpoint's trained "
                            "value, else 256); 64 runs the native Triton block-sparse path, 128 requires the "
                            "ptx_blackwell kernel")
        parser.add_argument("--master-port",
                            type=int,
                            default=cls.master_port,
                            help="Master port for distributed training/inference")
        parser.add_argument("--enable-stage-verification",
                            action=StoreBoolean,
                            default=cls.enable_stage_verification,
                            help="Enable input/output verification for pipeline stages")
        parser.add_argument("--override-text-encoder-safetensors",
                            type=str,
                            default=cls.override_text_encoder_safetensors,
                            help="Path to safetensors file for text encoder override")
        parser.add_argument("--override-text-encoder-quant",
                            type=str,
                            choices=QUANTIZATION_METHODS,
                            default=cls.override_text_encoder_quant,
                            help="Quantization method for text encoder override")
        parser.add_argument("--override-transformer-cls-name",
                            type=str,
                            default=cls.override_transformer_cls_name,
                            help="Override transformer cls name")
        parser.add_argument("--override-pipeline-cls-name",
                            type=str,
                            default=cls.override_pipeline_cls_name,
                            help="Override pipeline cls name")
        parser.add_argument("--init-weights-from-safetensors",
                            type=str,
                            help="Path to safetensors file for initial weight loading")
        parser.add_argument("--init-weights-from-safetensors-2",
                            type=str,
                            help="Path to safetensors file for initial weight loading")
        PipelineConfig.add_cli_args(parser)
        PreprocessConfig.add_cli_args(parser)
        return parser

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "FastVideoArgs":
        provided_args = clean_cli_args(args)
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if f.name == 'pipeline_config':
                kwargs[f.name] = PipelineConfig.from_kwargs(provided_args)
            elif f.name == 'preprocess_config':
                kwargs[f.name] = PreprocessConfig.from_kwargs(provided_args)
            elif f.name == 'torch_compile_kwargs':
                compile_kwargs = getattr(args, f.name, None)
                try:
                    kwargs[f.name] = json.loads(compile_kwargs) if compile_kwargs else {}
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON for torch_compile_kwargs: {e}") from e
            else:
                owner = FastVideoArgs if f.name in ("mode", "workload_type") else cls
                kwargs[f.name] = _cli_value(args, f, getattr(owner, f.name, None))
        return cls(**kwargs)

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> "FastVideoArgs":
        if 'mode' in kwargs and isinstance(kwargs['mode'], str):
            kwargs['mode'] = ExecutionMode.from_string(kwargs['mode'])

        if 'workload_type' in kwargs and isinstance(kwargs['workload_type'], str):
            kwargs['workload_type'] = WorkloadType.from_string(kwargs['workload_type'])

        kwargs['pipeline_config'] = PipelineConfig.from_kwargs(kwargs)
        # PipelineConfig also has a disable_autocast field and pops it from kwargs, but the stages read this one.
        kwargs.setdefault('disable_autocast', kwargs['pipeline_config'].disable_autocast)
        kwargs['preprocess_config'] = PreprocessConfig.from_kwargs(kwargs)
        # Pipeline-specific CLI args live in PipelineConfig and must not be forwarded to the constructor.
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in kwargs.items() if k in valid_fields})

    def check_fastvideo_args(self) -> None:
        """Validate inference arguments for consistency"""
        if self.dist_timeout is not None and self.dist_timeout <= 0:
            raise ValueError(f"dist_timeout must be greater than zero seconds, got {self.dist_timeout}")

        assert isinstance(self.mode, ExecutionMode), f"Mode must be an ExecutionMode enum, got {type(self.mode)}"
        assert self.mode in ExecutionMode.choices(), f"Invalid execution mode: {self.mode}"

        assert isinstance(self.workload_type,
                          WorkloadType), f"Workload type must be a WorkloadType enum, got {type(self.workload_type)}"
        assert self.workload_type in WorkloadType.choices(), f"Invalid workload type: {self.workload_type}"

        if self.mode in [ExecutionMode.DISTILLATION, ExecutionMode.FINETUNING] and self.inference_mode:
            logger.warning("Mode is 'training' but inference_mode is True. Setting inference_mode to False.")
            self.inference_mode = False
        elif self.mode in [ExecutionMode.INFERENCE, ExecutionMode.PREPROCESS] and not self.inference_mode:
            logger.warning("Mode is '%s' but inference_mode is False. Setting inference_mode to True.", self.mode)
            self.inference_mode = True

        # Inference policy must wait until a worker owns and binds its device:
        # a unified-memory device disables layerwise offload before conflicts
        # are resolved, preserving an explicit FSDP request. Training does not
        # pass through the inference worker boundary, so retain its historical
        # constructor-time normalization.
        if not self.inference_mode:
            self._resolve_device_offload_conflicts()
            assert self.hsdp_replicate_dim != -1, "hsdp_replicate_dim must be set for training"
            assert self.hsdp_shard_dim != -1, "hsdp_shard_dim must be set for training"
            assert self.sp_size != -1, "sp_size must be set for training"

        if self.tp_size == -1:
            self.tp_size = 1
        if self.sp_size == -1:
            self.sp_size = self.num_gpus
        if self.hsdp_shard_dim == -1:
            self.hsdp_shard_dim = self.num_gpus

        if self.h3_encoder_split:
            # The denoise group owns SP; its size (num_gpus - encoder workers)
            # need not divide num_gpus, so the encoder group's ranks are exempt
            # from the divisibility contract below. The worker-side DiT init
            # still pins the real constraint (heads % denoise size).
            if self.distributed_executor_backend != "ray":
                raise ValueError("MiniMax-H3 h3_encoder_split requires distributed_executor_backend='ray'.")
            # ``h3_encoder_nodes`` counts nodes here while the executor resolves
            # the encoder group from placement (every worker on those nodes), so
            # the driver can only check the lower bound. The heads-divisibility
            # check needs the worker count and lives in the executor and in the
            # worker-side DiT init.
            if self.num_gpus <= self.h3_encoder_nodes:
                raise ValueError(f"MiniMax-H3 h3_encoder_split needs num_gpus ({self.num_gpus}) > "
                                 f"h3_encoder_nodes ({self.h3_encoder_nodes}).")
            if self.sp_size not in (-1, self.num_gpus):
                logger.info(
                    "MiniMax-H3 h3_encoder_split: ignoring sp_size=%d; the denoise ranks run SP with "
                    "num_gpus - h3_encoder_workers.", self.sp_size)
        else:
            assert self.sp_size <= self.num_gpus and self.num_gpus % self.sp_size == 0, "num_gpus must >= and be divisible by sp_size"
        assert self.hsdp_replicate_dim <= self.num_gpus and self.num_gpus % self.hsdp_replicate_dim == 0, "num_gpus must >= and be divisible by hsdp_replicate_dim"
        assert self.hsdp_shard_dim <= self.num_gpus and self.num_gpus % self.hsdp_shard_dim == 0, "num_gpus must >= and be divisible by hsdp_shard_dim"

        if self.num_gpus < max(self.tp_size, self.sp_size):
            self.num_gpus = max(self.tp_size, self.sp_size)

        if self.pipeline_config is None:
            raise ValueError("pipeline_config is not set in FastVideoArgs")

        self.pipeline_config.check_pipeline_config()

        if self.mode == ExecutionMode.PREPROCESS:
            if self.preprocess_config is None:
                raise ValueError("preprocess_config is not set in FastVideoArgs when mode is PREPROCESS")
            if self.preprocess_config.model_path == "":
                self.preprocess_config.model_path = self.model_path
            if not self.pipeline_config.vae_config.load_encoder:
                self.pipeline_config.vae_config.load_encoder = True
            self.preprocess_config.check_preprocess_config()

    def _resolve_device_offload_conflicts(self) -> None:
        """Resolve offload modes after device-local policy has been applied."""
        from fastvideo.platforms import current_platform

        if current_platform.is_mps():
            self.use_fsdp_inference = False
            self.dit_layerwise_offload = False

        if self.dit_layerwise_offload:
            if self.use_fsdp_inference:
                logger.warning("dit_layerwise_offload is enabled, automatically disabling use_fsdp_inference.")
                self.use_fsdp_inference = False
            if self.dit_cpu_offload:
                logger.warning("dit_layerwise_offload is enabled, automatically disabling dit_cpu_offload.")
                self.dit_cpu_offload = False

    @staticmethod
    def _device_name(device_id: int) -> str:
        from fastvideo.platforms import current_platform

        try:
            return current_platform.get_device_name(device_id)
        except Exception:
            # Device naming is diagnostic only. NVML can be unavailable on an integrated GPU (for example Jetson),
            # and its physical-ordinal lookup cannot interpret CUDA_VISIBLE_DEVICES UUID/MIG selectors. Neither
            # case should undo an authoritative driver classification.
            return current_platform.device_name

    def finalize_device_offload_policy(self, device_id: int = 0) -> bool:
        """Apply device-local memory policy, then resolve incompatible modes."""
        has_unified_memory = self.disable_offload_on_unified_memory(device_id)
        if self.lazy_module_load is None:
            self.lazy_module_load = bool(has_unified_memory) and not self.training_mode
            if self.lazy_module_load:
                logger.info(
                    "Enabling lazy_module_load: %s has unified memory, so encoder, DiT, and VAEs cannot stay "
                    "resident together. Pass --no-lazy-module-load to keep every component loaded.",
                    self._device_name(device_id),
                )
        self._resolve_device_offload_conflicts()
        return has_unified_memory

    def disable_offload_on_unified_memory(self, device_id: int = 0, *, offload_flag: str | None = None) -> bool:
        """Disable host offload after a worker has selected its device.

        The unified-memory probe may initialize a CUDA context, so call this only
        inside a device-owning process, after selecting and binding ``device_id``.
        Returns whether the device has unified memory and, when ``offload_flag``
        is given, this policy covers that component role.
        """
        from fastvideo.platforms import current_platform

        cached_device_id = getattr(self, "_unified_memory_device_id", None)
        cached_result = getattr(self, "_unified_memory_result", None)
        if cached_device_id != device_id or cached_result is None:
            cached_result = current_platform.has_unified_memory(device_id)
            self._unified_memory_device_id = device_id
            self._unified_memory_result = cached_result

        if not cached_result:
            return False

        enabled_flags = [flag for flag in UNIFIED_MEMORY_OFFLOAD_FLAGS if getattr(self, flag)]
        if enabled_flags:
            device_name = self._device_name(device_id)
            for flag in enabled_flags:
                logger.info(
                    "Disabling %s: %s has unified memory, so moving weights to the host duplicates "
                    "them rather than freeing device memory.", flag, device_name)
                setattr(self, flag, False)
        return offload_flag is None or offload_flag in UNIFIED_MEMORY_OFFLOAD_FLAGS


_current_fastvideo_args = None


def prepare_fastvideo_args(argv: list[str]) -> FastVideoArgs:
    """Parse ``argv`` (typically ``sys.argv[1:]``) and make the result the current FastVideo args."""
    parser = FlexibleArgumentParser()
    FastVideoArgs.add_cli_args(parser)
    fastvideo_args = FastVideoArgs.from_cli_args(parser.parse_args(argv))
    global _current_fastvideo_args
    _current_fastvideo_args = fastvideo_args
    return fastvideo_args


@contextmanager
def set_current_fastvideo_args(fastvideo_args: FastVideoArgs):
    """Temporarily set the global fastvideo config, so that modules can read it during model initialization."""
    global _current_fastvideo_args
    old_fastvideo_args = _current_fastvideo_args
    try:
        _current_fastvideo_args = fastvideo_args
        yield
    finally:
        _current_fastvideo_args = old_fastvideo_args


def get_current_fastvideo_args() -> FastVideoArgs:
    if _current_fastvideo_args is None:
        # TODO(will): CI tests of custom ops/modules usually don't set the config; may need to handle this.
        raise ValueError("Current fastvideo args is not set.")
    return _current_fastvideo_args


# Stamped on a DiT by whichever code path actually attaches the compile:
# ``ComposedPipelineBase._compile_pipeline_module_instance`` for the
# pipeline-level compile, ``_compile_model_regions`` for the regional one.
DIT_COMPILE_CUDAGRAPHS_ATTR = "_fastvideo_compile_records_cudagraphs"


def compile_kwargs_record_cudagraphs(compile_kwargs: dict[str, Any] | None) -> bool:
    """Whether these ``torch.compile`` kwargs make inductor record CUDA graphs."""
    kwargs = compile_kwargs or {}
    if kwargs.get("disable"):
        return False
    options = kwargs.get("options") or {}
    return kwargs.get("mode") in ("reduce-overhead", "max-autotune") or bool(options.get("triton.cudagraphs"))


def dit_compile_uses_cudagraphs(module: Any) -> bool:
    """Whether the compile attached to ``module`` records CUDA graphs (cudagraph trees).

    Reads the stamp left by the code path that compiled this module, because the
    request flags cannot answer it: with ``use_fsdp_inference=True`` a transformer
    that is not an ``FSDPModule`` is still compiled, and ``inference_torch_compile``
    can reach cudagraphs through ``torch_compile_kwargs["options"]["triton.cudagraphs"]``.
    """
    return bool(getattr(module, DIT_COMPILE_CUDAGRAPHS_ATTR, False))


@dataclasses.dataclass
class TrainingArgs(FastVideoArgs):
    """FastVideoArgs plus training-specific arguments, which take precedence in case of conflicts."""

    # Generic runner entry point (fastvideo/training/runner.py)
    pipeline_class: str = ""
    pipeline_module: str = ""

    data_path: str = ""
    dataloader_num_workers: int = 0
    num_height: int = 0
    num_width: int = 0
    num_frames: int = 0

    train_batch_size: int = 0
    num_latent_t: int = 0
    group_frame: bool = False
    group_resolution: bool = False

    pretrained_model_name_or_path: str = ""

    real_score_model_path: str = ""  # path for real score (teacher) model
    fake_score_model_path: str = ""  # path for fake score (critic) model

    ema_decay: float = 0.0
    ema_start_step: int = 0
    training_cfg_rate: float = 0.0
    precondition_outputs: bool = False

    validation_dataset_file: str = ""
    validation_preprocessed_path: str = ""
    validation_sampling_steps: str = ""
    validation_guidance_scale: str = ""
    validation_steps: float = 0.0
    log_validation: bool = False
    trackers: list[str] = dataclasses.field(default_factory=list)
    tracker_project_name: str = ""
    wandb_run_name: str = ""
    seed: int | None = None

    output_dir: str = ""
    checkpoints_total_limit: int = 0
    resume_from_checkpoint: str = ""  # specify the checkpoint folder to resume from

    num_train_epochs: int = 0
    max_train_steps: int = 0
    gradient_accumulation_steps: int = 0
    learning_rate: float = 0.0
    scale_lr: bool = False
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    max_grad_norm: float = 0.0
    enable_gradient_checkpointing_type: str | None = None
    selective_checkpointing: float = 0.0
    mixed_precision: str = ""
    train_sp_batch_size: int = 0
    fsdp_sharding_startegy: str = ""

    weighting_scheme: str = ""
    logit_mean: float = 0.0
    logit_std: float = 1.0
    mode_scale: float = 0.0

    num_euler_timesteps: int = 0
    lr_num_cycles: int = 0
    lr_power: float = 0.0
    min_lr_ratio: float = 0.5  # minimum learning rate ratio for cosine_with_min_lr scheduler
    not_apply_cfg_solver: bool = False
    distill_cfg: float = 0.0
    scheduler_type: str = ""
    linear_quadratic_threshold: float = 0.0
    linear_range: float = 0.0
    weight_decay: float = 0.0
    betas: str = "0.9,0.999"  # betas for optimizer, format: "beta1,beta2"
    use_ema: bool = False
    multi_phased_distill_schedule: str = ""
    pred_decay_weight: float = 0.0
    pred_decay_type: str = ""
    hunyuan_teacher_disable_cfg: bool = False

    master_weight_type: str = ""

    VSA_decay_rate: float = 0.01  # decay rate -> 0.02
    VSA_decay_interval_steps: int = 1  # decay interval steps -> 50
    # Reuse the per-step padded VSA tile buffer across attention layers during
    # training. Defaults to False: under full activation checkpointing the
    # cached buffer survives into the backward recompute and inflates peak
    # memory (see #1423). Enable on memory-rich setups to keep the per-step
    # buffer-reuse speedup.
    VSA_cache_tile_buf: bool = False

    lora_rank: int | None = None
    lora_alpha: int | None = None
    lora_training: bool = False
    ltx2_first_frame_conditioning_p: float = 0.1

    generator_update_interval: int = 5
    dfake_gen_update_ratio: int = 5  # self-forcing: how often to train generator vs critic
    min_timestep_ratio: float = 0.2
    max_timestep_ratio: float = 0.98
    # CFG scale applied to the real (teacher) score in the DMD loss, using the
    # parameterization `x = x_cond + w * (x_cond - x_uncond)`. This differs
    # from the Ho & Salimans form `x_uncond + w * (x_cond - x_uncond)` by an
    # offset of 1: `w_here = w_standard - 1`. So `w=0` recovers the
    # conditional output, `w=-1` recovers the unconditional output, and the
    # default 3.5 corresponds to a standard CFG scale of 4.5. Matches the
    # original DMD2 reference implementation.
    real_score_guidance_scale: float = 3.5
    fake_score_learning_rate: float = 0.0  # separate learning rate for fake_score_transformer, if 0.0, use learning_rate
    fake_score_lr_scheduler: str = "constant"  # separate lr scheduler for fake_score_transformer, if not set, use lr_scheduler
    fake_score_betas: str = "0.9,0.999"  # betas for fake score optimizer, format: "beta1,beta2"
    training_state_checkpointing_steps: int = 0  # for resuming training
    weight_only_checkpointing_steps: int = 0  # for inference
    log_visualization: bool = False
    visualization_steps: int = 0
    # simulate generator forward to match inference
    simulate_generator_forward: bool = False
    warp_denoising_step: bool = False

    num_frame_per_block: int = 3
    independent_first_frame: bool = False
    enable_gradient_masking: bool = True
    gradient_mask_last_n_frames: int = 21
    same_step_across_blocks: bool = False  # Use same exit timestep for all blocks
    last_step_only: bool = False  # Only use the last timestep for training
    context_noise: int = 0  # Context noise level for cache updates

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "TrainingArgs":
        provided_args = clean_cli_args(args)
        logger.info(provided_args)
        kwargs: dict[str, Any] = {}
        fixed_defaults = {"mode": ExecutionMode.FINETUNING, "workload_type": WorkloadType.T2V}
        for f in dataclasses.fields(cls):
            if f.name == 'pipeline_config':
                kwargs[f.name] = PipelineConfig.from_kwargs(provided_args)
            else:
                default = None if f.default is dataclasses.MISSING else f.default
                kwargs[f.name] = _cli_value(args, f, fixed_defaults.get(f.name, default))
        return cls(**kwargs)

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        cls = TrainingArgs
        parser.add_argument("--data-path", type=str, required=True, help="Path to parquet files")
        parser.add_argument("--transformer-quant",
                            type=str,
                            help="Quantization config name for the DiT (e.g. nvfp4_qat_train for QAT-finetune FP4 "
                            "linear with a straight-through estimator). Resolved to a QuantizationConfig and pinned "
                            "on dit_config.quant_config.")
        parser.add_argument("--dataloader-num-workers",
                            type=int,
                            required=True,
                            help="Number of workers for dataloader")
        parser.add_argument("--num-height", type=int, required=True, help="Number of heights")
        parser.add_argument("--num-width", type=int, required=True, help="Number of widths")
        parser.add_argument("--num-frames", type=int, required=True, help="Number of frames")
        parser.add_argument("--train-batch-size", type=int, required=True, help="Training batch size")
        parser.add_argument("--num-latent-t", type=int, required=True, help="Number of latent time steps")
        parser.add_argument("--group-frame", action=StoreBoolean, help="Whether to group frames during training")
        parser.add_argument("--group-resolution",
                            action=StoreBoolean,
                            help="Whether to group resolutions during training")
        parser.add_argument("--pretrained-model-name-or-path",
                            type=str,
                            required=True,
                            help="Path to pretrained model or model name")
        parser.add_argument("--dit-model-name-or-path", type=str, help="Path to DiT model or model name")
        parser.add_argument("--cache-dir", type=str, help="Directory to cache models")
        parser.add_argument("--generator-model-path",
                            type=str,
                            help="Path to generator (student) model for DMD distillation")
        parser.add_argument("--real-score-model-path",
                            type=str,
                            help="Path to real score (teacher) model for DMD distillation")
        parser.add_argument("--fake-score-model-path",
                            type=str,
                            help="Path to fake score (critic) model for DMD distillation")
        parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay rate")
        parser.add_argument("--ema-start-step", type=int, default=0, help="Step to start EMA")
        parser.add_argument("--training-cfg-rate", type=float, help="Classifier-free guidance scale")
        parser.add_argument("--precondition-outputs",
                            action=StoreBoolean,
                            help="Whether to precondition the outputs of the model")
        parser.add_argument("--validation-dataset-file", type=str, help="Path to unprocessed validation dataset")
        parser.add_argument("--validation-preprocessed-path", type=str, help="Path to processed validation dataset")
        parser.add_argument("--validation-sampling-steps", type=str, help="Validation sampling steps")
        parser.add_argument("--validation-guidance-scale", type=str, help="Validation guidance scale")
        parser.add_argument("--validation-steps", type=float, help="Number of validation steps")
        parser.add_argument("--log-validation", action=StoreBoolean, help="Whether to log validation results")
        parser.add_argument("--visualization-steps", type=int, help="Number of visualization steps")
        parser.add_argument("--tracker-project-name", type=str, help="Project name for tracking")
        parser.add_argument("--wandb-run-name", type=str, help="Run name for wandb")
        parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic training")
        parser.add_argument("--output-dir", type=str, required=True, help="Output directory for checkpoints and logs")
        parser.add_argument("--checkpoints-total-limit", type=int, help="Maximum number of checkpoints to keep")
        parser.add_argument("--training-state-checkpointing-steps",
                            type=int,
                            help="Steps between training state checkpoints (for resuming training)")
        parser.add_argument("--weight-only-checkpointing-steps",
                            type=int,
                            help="Steps between weight-only checkpoints (for inference)")
        parser.add_argument("--resume-from-checkpoint", type=str, help="Path to checkpoint to resume from")
        parser.add_argument("--logging-dir", type=str, help="Directory for logging")
        parser.add_argument("--num-train-epochs", type=int, help="Number of training epochs")
        parser.add_argument("--max-train-steps", type=int, help="Maximum number of training steps")
        parser.add_argument("--gradient-accumulation-steps", type=int, help="Number of steps to accumulate gradients")
        parser.add_argument("--learning-rate", type=float, required=True, help="Learning rate")
        parser.add_argument("--scale-lr", action=StoreBoolean, help="Whether to scale learning rate")
        parser.add_argument("--lr-scheduler", type=str, default="constant", help="Learning rate scheduler type")
        parser.add_argument("--lr-warmup-steps", type=int, default=10, help="Number of warmup steps for learning rate")
        parser.add_argument("--max-grad-norm", type=float, help="Maximum gradient norm")
        parser.add_argument("--enable-gradient-checkpointing-type",
                            type=str,
                            choices=["full", "ops", "block_skip"],
                            help="Gradient checkpointing type")
        parser.add_argument("--selective-checkpointing", type=float, help="Selective checkpointing threshold")
        parser.add_argument("--mixed-precision", type=str, help="Mixed precision training type")
        parser.add_argument("--train-sp-batch-size", type=int, help="Training spatial parallelism batch size")
        parser.add_argument("--fsdp-sharding-strategy", type=str, help="FSDP sharding strategy")
        parser.add_argument("--weighting_scheme",
                            type=str,
                            default="uniform",
                            choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "uniform"])
        parser.add_argument("--logit_mean",
                            type=float,
                            default=0.0,
                            help="mean to use when using the `'logit_normal'` weighting scheme.")
        parser.add_argument("--logit_std",
                            type=float,
                            default=1.0,
                            help="std to use when using the `'logit_normal'` weighting scheme.")
        parser.add_argument("--mode_scale",
                            type=float,
                            default=1.29,
                            help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the "
                            "`weighting_scheme`.")
        parser.add_argument("--num-euler-timesteps", type=int, help="Number of Euler timesteps")
        parser.add_argument("--lr-num-cycles", type=int, help="Number of learning rate cycles")
        parser.add_argument("--lr-power", type=float, help="Learning rate power")
        parser.add_argument("--min-lr-ratio",
                            type=float,
                            default=cls.min_lr_ratio,
                            help="Minimum learning rate ratio for cosine_with_min_lr scheduler")
        parser.add_argument("--not-apply-cfg-solver", action=StoreBoolean, help="Whether to not apply CFG solver")
        parser.add_argument("--distill-cfg", type=float, help="Distillation CFG scale")
        parser.add_argument("--scheduler-type", type=str, help="Scheduler type")
        parser.add_argument("--linear-quadratic-threshold", type=float, help="Linear quadratic threshold")
        parser.add_argument("--linear-range", type=float, help="Linear range")
        parser.add_argument("--weight-decay", type=float, help="Weight decay")
        parser.add_argument("--betas", type=str, default=cls.betas, help="Betas for optimizer (format: 'beta1,beta2')")
        parser.add_argument("--use-ema", action=StoreBoolean, help="Whether to use EMA")
        parser.add_argument("--multi-phased-distill-schedule", type=str, help="Multi-phased distillation schedule")
        parser.add_argument("--pred-decay-weight", type=float, help="Prediction decay weight")
        parser.add_argument("--pred-decay-type", type=str, help="Prediction decay type")
        parser.add_argument("--hunyuan-teacher-disable-cfg",
                            action=StoreBoolean,
                            help="Whether to disable CFG for Hunyuan teacher")
        parser.add_argument("--master-weight-type", type=str, help="Master weight type")
        parser.add_argument("--VSA-decay-rate", type=float, default=cls.VSA_decay_rate, help="VSA decay rate")
        parser.add_argument("--VSA-decay-interval-steps",
                            type=int,
                            default=cls.VSA_decay_interval_steps,
                            help="VSA decay interval steps")
        parser.add_argument("--VSA-cache-tile-buf",
                            action=StoreBoolean,
                            default=cls.VSA_cache_tile_buf,
                            help="Reuse the per-step padded VSA tile buffer across attention layers during training. "
                            "Off by default to avoid the activation-checkpointing OOM (#1423); enable on memory-rich "
                            "setups for the per-step buffer-reuse speedup.")
        parser.add_argument("--lora-training", action=StoreBoolean, help="Whether to use LoRA training")
        parser.add_argument("--lora-rank", type=int, help="LoRA rank")
        parser.add_argument("--lora-alpha", type=int, help="LoRA alpha")
        parser.add_argument("--ltx2-first-frame-conditioning-p",
                            type=float,
                            default=cls.ltx2_first_frame_conditioning_p,
                            help="Probability of conditioning on the first frame during LTX-2 training")
        parser.add_argument("--moba-config-path",
                            type=str,
                            help="Path to a JSON file containing V-MoBA specific configurations.")
        parser.add_argument("--generator-update-interval",
                            type=int,
                            default=cls.generator_update_interval,
                            help="Ratio of student updates to critic updates.")
        parser.add_argument("--dfake-gen-update-ratio",
                            type=int,
                            default=cls.dfake_gen_update_ratio,
                            help="Self-forcing: How often to train generator vs critic (train generator every N "
                            "steps).")
        parser.add_argument("--min-timestep-ratio",
                            type=float,
                            default=cls.min_timestep_ratio,
                            help="Minimum step ratio")
        parser.add_argument("--max-timestep-ratio",
                            type=float,
                            default=cls.max_timestep_ratio,
                            help="Maximum step ratio")
        parser.add_argument("--real-score-guidance-scale",
                            type=float,
                            default=cls.real_score_guidance_scale,
                            help="Teacher CFG scale for the real score in the DMD loss. Uses the parameterization "
                            "x_cond + w * (x_cond - x_uncond), so w=0 -> cond, w=-1 -> uncond, and the relation to "
                            "standard CFG is w_standard = w + 1 (default 3.5 == standard 4.5).")
        parser.add_argument("--fake-score-learning-rate",
                            type=float,
                            default=cls.fake_score_learning_rate,
                            help="Learning rate for fake score transformer")
        parser.add_argument("--fake-score-betas",
                            type=str,
                            default=cls.fake_score_betas,
                            help="Betas for fake score optimizer (format: 'beta1,beta2')")
        parser.add_argument("--fake-score-lr-scheduler",
                            type=str,
                            default=cls.fake_score_lr_scheduler,
                            help="Learning rate scheduler for fake score transformer")
        parser.add_argument("--log-visualization", action=StoreBoolean, help="Whether to log visualization")
        parser.add_argument("--simulate-generator-forward",
                            action=StoreBoolean,
                            help="Whether to simulate generator forward to match inference")
        parser.add_argument("--warp-denoising-step",
                            action=StoreBoolean,
                            help="Whether to warp denoising step according to the scheduler time shift")
        parser.add_argument("--num-frame-per-block",
                            type=int,
                            default=cls.num_frame_per_block,
                            help="Number of frames per block for causal generation")
        parser.add_argument("--independent-first-frame",
                            action=StoreBoolean,
                            help="Whether the first frame is independent in causal generation")
        parser.add_argument("--enable-gradient-masking",
                            action=StoreBoolean,
                            help="Whether to enable frame-level gradient masking")
        parser.add_argument("--gradient-mask-last-n-frames",
                            type=int,
                            default=cls.gradient_mask_last_n_frames,
                            help="Number of last frames to enable gradients for")
        parser.add_argument("--validate-cache-structure",
                            action=StoreBoolean,
                            help="Whether to validate KV cache structure (debug flag)")
        parser.add_argument("--same-step-across-blocks",
                            action=StoreBoolean,
                            help="Whether to use the same exit timestep for all blocks")
        parser.add_argument("--last-step-only",
                            action=StoreBoolean,
                            help="Whether to only use the last timestep for training")
        parser.add_argument("--context-noise",
                            type=int,
                            default=cls.context_noise,
                            help="Context noise level for cache updates")
        return parser


def parse_int_list(value: str) -> list[int]:
    if not value:
        return []
    return [int(x.strip()) for x in value.split(",")]
