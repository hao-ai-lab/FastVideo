# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastvideo.train.utils.training_config import DataConfig


def _build_parquet_loader(
    data_config: DataConfig,
    parquet_schema: Any,
    text_padding_length: int | None,
    cfg_rate: float | None = None,
    **extra: Any,
) -> Any:
    from fastvideo.dataset import build_parquet_map_style_dataloader

    rate = float(data_config.training_cfg_rate or 0.0) if cfg_rate is None else float(cfg_rate)
    return build_parquet_map_style_dataloader(
        data_config.data_path,
        data_config.train_batch_size,
        num_data_workers=data_config.dataloader_num_workers,
        parquet_schema=parquet_schema,
        cfg_rate=rate,
        drop_last=True,
        text_padding_length=text_padding_length,
        require_existing_parquet_cache=getattr(data_config, "require_existing_parquet_cache", False),
        seed=int(data_config.seed or 0),
        **extra,
    )[1]


def build_parquet_t2v_train_dataloader(
    data_config: DataConfig,
    *,
    text_len: int | None,
    parquet_schema: Any,
    cfg_rate: float | None = None,
    max_presentation_tokens: int | None = None,
    gradient_accumulation_steps: int | None = None,
) -> Any:
    pack = getattr(data_config, "cross_sample_sequence_packing", None)
    pack_on = bool(getattr(pack, "enabled", False))
    if pack_on and gradient_accumulation_steps is None:
        raise ValueError("Packed dataloading requires gradient_accumulation_steps for document-mean loss weighting")
    return _build_parquet_loader(
        data_config,
        parquet_schema,
        None if text_len is None else int(text_len),
        cfg_rate=cfg_rate,
        max_presentation_tokens=max_presentation_tokens,
        native_shape_bucketing=bool(getattr(data_config, "native_shape_bucketing", False)),
        fixed_sequence_capacities=getattr(data_config, "fixed_sequence_capacities", None),
        sequence_packing_enabled=pack_on,
        sequence_packing_max_joint_tokens=getattr(pack, "max_joint_tokens", None),
        sequence_packing_max_samples_per_pack=getattr(pack, "max_samples_per_pack", None),
        gradient_accumulation_steps=1 if gradient_accumulation_steps is None else gradient_accumulation_steps,
    )


def build_parquet_matrixgame2_train_dataloader(
    data_config: DataConfig,
    *,
    parquet_schema: Any,
) -> Any:
    return _build_parquet_loader(data_config, parquet_schema, 512)
