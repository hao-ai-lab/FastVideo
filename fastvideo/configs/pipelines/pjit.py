# SPDX-License-Identifier: Apache-2.0
"""Text-to-image inference with Linum's pixel-space Pyramid-JiT checkpoint."""

import math
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, ClassVar

from fastvideo.configs.models.dits.pjit import PJiTConfig
from fastvideo.configs.models.encoders.qwen3_5 import Qwen3_5TextConfig
from fastvideo.configs.pipelines.base import PipelineConfig

if TYPE_CHECKING:
    from fastvideo.api.sampling_param import SamplingParam
    from fastvideo.api.schema import GenerationRequest
    from fastvideo.fastvideo_args import FastVideoArgs


@dataclass
class PJiTPipelineConfig(PipelineConfig):
    default_workload_type: ClassVar[str] = "t2i"
    separate_image_outputs: ClassVar[bool] = True
    dit_config: PJiTConfig = field(default_factory=PJiTConfig)
    dit_precision: str = "fp32"
    text_encoder_configs: tuple[Qwen3_5TextConfig, ...] = field(default_factory=lambda: (Qwen3_5TextConfig(), ))
    text_encoder_precisions: tuple[str, ...] = ("bf16", )
    qwen_model_path: str = "Qwen/Qwen3.5-4B"
    qwen_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    vae_tiling: bool = False
    vae_sp: bool = False
    # Linum's published CUDA noise draw uses the H100 SXM's 132 SMs.
    noise_sm_count: int | None = 132
    noise_scale: float = 4.0
    apg_momentum: float = -0.75
    apg_eta: float = 0.0
    apg_rescale: float = 10.0

    def resolve_checkpoint_settings(self, fastvideo_args: "FastVideoArgs") -> None:
        # Validate before the worker can normalize away an explicit FSDP request.
        from fastvideo.fastvideo_args import WorkloadType

        args = fastvideo_args
        if args.workload_type != WorkloadType.T2I:
            raise ValueError("P-JiT requires workload_type='t2i'.")
        if args.num_gpus != 1 or args.sp_size not in (-1, 1) or args.tp_size not in (-1, 1) or args.use_fsdp_inference:
            raise ValueError("P-JiT supports single-device inference with sp_size=1, tp_size=1 and FSDP disabled.")
        if args.lora_path is not None:
            raise ValueError("P-JiT runs the released base transformer and does not support a LoRA adapter.")
        if args.init_weights_from_safetensors or args.init_weights_from_safetensors_2:
            raise ValueError("P-JiT loads transformer weights from the checkpoint directory. Set model_path to the "
                             "directory containing config.json and model.safetensors.")
        if args.override_transformer_cls_name is not None:
            raise ValueError("P-JiT uses the PyramidJiT transformer class. Leave override_transformer_cls_name unset.")
        if args.output_type == "latent":
            raise ValueError("P-JiT outputs RGB pixels. Latent output is unsupported.")
        if args.disable_autocast:
            raise ValueError("P-JiT requires BF16 autocast for the transformer. Set engine.disable_autocast to false.")

    def check_pipeline_config(self) -> None:
        super().check_pipeline_config()
        if self.dit_config.quant_config is not None:
            raise ValueError("P-JiT requires fp32 master weights and does not support transformer quantization.")
        if self.dit_precision != "fp32" or tuple(self.text_encoder_precisions) != ("bf16", ):
            raise ValueError("P-JiT requires fp32 transformer weights and a bf16 Qwen text encoder.")
        if self.noise_sm_count is not None and (type(self.noise_sm_count) is not int or self.noise_sm_count < 1):
            raise ValueError("noise_sm_count must be a positive integer or None.")
        for name in ("noise_scale", "apg_momentum", "apg_eta", "apg_rescale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"P-JiT {name} must be a finite number.")

    def apply_request_constraints(self, request: "GenerationRequest",
                                  sampling_param: "SamplingParam") -> "SamplingParam":
        # The generator sizes its CPU output buffer before worker-stage validation.
        count = sampling_param.num_videos_per_prompt
        if type(count) is not int or count < 1:
            raise ValueError("P-JiT num_videos_per_prompt must be a positive integer.")
        if sampling_param.num_frames != 1:
            raise ValueError("P-JiT generates still images and requires num_frames=1.")
        # The public API also accepts media and controls for video families. PJiT consumes only
        # caption files and optional initial pixel noise from this section of the request.
        for option in fields(request.inputs):
            if option.name in ("prompt_path", "latents"):
                continue
            value = getattr(request.inputs, option.name)
            if value is None or (isinstance(value, str | list | tuple) and not value):
                continue
            raise ValueError(f"P-JiT does not support request.inputs.{option.name} for text-to-image generation.")
        return sampling_param
