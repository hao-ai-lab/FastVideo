# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from fastvideo.configs.pipelines.base import PipelineConfig


@dataclass(slots=True)
class DistributedConfig:
    num_gpus: int = 1
    tp_size: int = 1
    sp_size: int = 1
    hsdp_replicate_dim: int = 1
    hsdp_shard_dim: int = -1
    pin_cpu_memory: bool = False
    strategy: str = "fsdp"


@dataclass(slots=True)
class CrossSampleSequencePackingConfig:
    enabled: bool = False
    max_joint_tokens: int | None = None
    max_samples_per_pack: int | None = None


@dataclass(slots=True)
class DataConfig:
    data_path: str | list[str] | dict[str, int] = ""
    preprocessed_data_type: str = "t2v"
    train_batch_size: int = 1
    dataloader_num_workers: int = 0
    training_cfg_rate: float = 0.0
    seed: int = 0
    num_height: int = 0
    num_width: int = 0
    num_latent_t: int = 0
    num_frames: int = 0
    native_shape_bucketing: bool = False
    fixed_sequence_capacities: list[int] | None = None
    max_presentation_tokens: int | None = None
    cross_sample_sequence_packing: CrossSampleSequencePackingConfig = field(
        default_factory=CrossSampleSequencePackingConfig
    )
    require_existing_parquet_cache: bool = False

    def __post_init__(self) -> None:
        if type(self.require_existing_parquet_cache) is not bool:
            raise ValueError("training.data.require_existing_parquet_cache must be a boolean")


@dataclass(slots=True)
class OptimizerConfig:
    learning_rate: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    lr_scheduler: str = "constant"
    lr_warmup_steps: int = 0
    lr_num_cycles: int = 0
    lr_power: float = 0.0
    min_lr_ratio: float = 0.5
    lr_milestones: tuple[int, ...] = ()
    lr_gamma: float = 0.1
    fused: bool = False


@dataclass(slots=True)
class TrainingLoopConfig:
    max_train_steps: int = 0
    gradient_accumulation_steps: int = 1
    fsdp_defer_backward_finalize: bool = False


@dataclass(slots=True)
class CheckpointConfig:
    output_dir: str = ""
    resume_from_checkpoint: str = ""
    training_state_checkpointing_steps: int = 0
    checkpoints_total_limit: int = 0
    save_inference_checkpoint_on_validation: bool = False
    inference_checkpoint_role: str = "student"
    inference_checkpoint_dtype: str = "bfloat16"
    inference_base_model_revision: str | None = None
    require_complete_training_checkpoint: bool = False
    checkpointing_start_step: int = 0
    reset_lr_on_resume: bool = False
    inference_checkpoints_total_limit: int = 0

    def __post_init__(self) -> None:
        if type(self.inference_checkpoints_total_limit) is not int or self.inference_checkpoints_total_limit < 0:
            raise ValueError("training.checkpoint.inference_checkpoints_total_limit must be a non-negative integer")


@dataclass(slots=True)
class TrackerConfig:
    trackers: list[str] = field(default_factory=list)
    entity: str = ""
    project_name: str = "fastvideo"
    run_name: str = ""


@dataclass(slots=True)
class PerformanceConfig:
    enabled: bool = True
    peak_tflops_per_gpu: float | None = None


@dataclass(slots=True)
class ModelTrainingConfig:
    weighting_scheme: str = "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    mode_scale: float = 1.0
    precondition_outputs: bool = False
    moba_config: dict = field(default_factory=dict)
    enable_gradient_checkpointing_type: str | None = None
    enable_torch_compile: bool = False
    compile_train_fn: bool = False
    torch_compile_kwargs: dict = field(default_factory=dict)
    minimax_h3_activation_offload_min_tokens: int = 0
    allow_low_precision_master_weights: bool = False
    minimax_h3_student_compile: Literal["off", "grad_only_full_block"] = "off"
    minimax_h3_compile_limit_fallback: bool = False
    minimax_h3_accumulated_recompile_limit: int = 1024

    def __post_init__(self) -> None:
        if self.minimax_h3_student_compile not in ("off", "grad_only_full_block"):
            raise ValueError("training.model.minimax_h3_student_compile must be off or grad_only_full_block")
        if type(self.minimax_h3_compile_limit_fallback) is not bool:
            raise ValueError("training.model.minimax_h3_compile_limit_fallback must be a boolean")
        limit = self.minimax_h3_accumulated_recompile_limit
        if type(limit) is not int or limit <= 0:
            raise ValueError("training.model.minimax_h3_accumulated_recompile_limit must be a positive integer")
        if self.minimax_h3_compile_limit_fallback and self.minimax_h3_student_compile != "grad_only_full_block":
            raise ValueError("H3 compile limit fallback requires grad_only_full_block")


@dataclass(slots=True)
class TrainingConfig:
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    loop: TrainingLoopConfig = field(default_factory=TrainingLoopConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    vsa_sparsity: float = 0.0
    vsa_cache_tile_buf: bool = False
    model: ModelTrainingConfig = field(default_factory=ModelTrainingConfig)
    pipeline_config: PipelineConfig | None = None
    model_path: str = ""
    dit_precision: str = "fp32"
    vsa_ref_keep_rate: float | None = None
    vsa_tile_size: int = 256
