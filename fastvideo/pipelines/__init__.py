# SPDX-License-Identifier: Apache-2.0
from typing import Any, cast

from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.logger import init_logger
from fastvideo.pipelines.composed_pipeline_base import ComposedPipelineBase
from fastvideo.pipelines.lora_pipeline import LoRAPipeline
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch, TrainingBatch
from fastvideo.pipelines.pipeline_registry import PipelineType
from fastvideo.registry import get_model_info
from fastvideo.utils import maybe_download_model

logger = init_logger(__name__)


class PipelineWithLoRA(LoRAPipeline, ComposedPipelineBase):
    pass


def build_pipeline(
    fastvideo_args: FastVideoArgs,
    pipeline_type: PipelineType | str = PipelineType.BASIC,
    *,
    loaded_modules: dict[str, Any] | None = None,
) -> PipelineWithLoRA:
    model_path = fastvideo_args.model_path
    type_label = pipeline_type.value if isinstance(pipeline_type, PipelineType) else pipeline_type
    logger.info("Building pipeline of type: %s", type_label)

    # Resolve the concrete pipeline from the small Hub manifest before
    # downloading large component weights.
    info = get_model_info(
        model_path=model_path,
        pipeline_type=pipeline_type,
        workload_type=fastvideo_args.workload_type,
        override_pipeline_cls_name=fastvideo_args.override_pipeline_cls_name,
        revision=fastvideo_args.revision,
    )
    pipeline_cls = info.pipeline_cls

    resolved_path = maybe_download_model(
        model_path,
        revision=fastvideo_args.revision,
        allow_patterns=pipeline_cls.get_hf_download_allow_patterns(),
    )
    logger.info("Model path: %s", resolved_path)

    if loaded_modules:
        pipeline = pipeline_cls(resolved_path, fastvideo_args, loaded_modules=loaded_modules)
    else:
        pipeline = pipeline_cls(resolved_path, fastvideo_args)
    logger.info("Pipelines instantiated")
    return cast(PipelineWithLoRA, pipeline)


__all__ = [
    "ComposedPipelineBase",
    "ForwardBatch",
    "LoRAPipeline",
    "TrainingBatch",
    "build_pipeline",
]
