# SPDX-License-Identifier: Apache-2.0
"""FastH3 OmniRef PDD transformer as a per-forward (rung) model for distillation.

One instance wraps ``transformer_ref`` of a FastH3 OmniRef PDD export and
exposes the eight PDD forwards of the deployed sampler one at a time:
``rung_scope`` installs exactly what ``MiniMaxH3DenoisingStage`` sets for
forward ``k`` and ``forward_rung`` runs the transformer. Teacher and student
load the same way, so a student whose quantization is disabled is the teacher.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from fastvideo.distributed import get_sp_group, get_world_group
from fastvideo.forward_context import set_forward_context
from fastvideo.logger import init_logger
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.activation_checkpoint import apply_activation_checkpointing, resolve_checkpointing_type
from fastvideo.train.utils.moduleloader import load_module_from_path

if TYPE_CHECKING:
    from fastvideo.attention.backends.fp4_vsa_qat import FP4AttentionNumerics
    from fastvideo.layers.quantization.nvfp4_qad import NVFP4QADPlan
    from fastvideo.train.models.minimax_h3.omniref_data import PreparedRow
    from fastvideo.train.utils.training_config import TrainingConfig

logger = init_logger(__name__)

# Block linears and norms; AdaLN, embeddings, the token refiner and the output heads stay frozen.
DEFAULT_TRAINABLE = (r"transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out|to_gate_compress|norm_q|norm_k)"
                     r"|norm1|norm2|ff\.(fc_in|fc_out))\.")
INFERENCE_FILE = "fastvideo_inference.json"


@dataclass(frozen=True)
class PDDContract:
    """The checkpoint's deployed sampling contract (``fastvideo_inference.json``)."""

    pdd_step_indices: tuple[int, ...]
    video_shift: float
    audio_shift: float
    vsa_sparsity: float
    vsa_tile_size: int
    vsa_ref_keep_rate: float | None

    @classmethod
    def read(cls, model_path: str) -> PDDContract:
        data = json.loads((Path(model_path) / INFERENCE_FILE).read_text())
        if data.get("model_type") != "ref2va" or "pdd_step_indices" not in data:
            raise ValueError(f"{model_path} is not a FastH3 Ref2VA PDD export")
        return cls(tuple(int(i) for i in data["pdd_step_indices"]), float(data["video_scheduler_shift"]),
                   float(data["audio_scheduler_shift"]), float(data["vsa_sparsity"]), int(data["vsa_tile_size"]),
                   data.get("vsa_ref_keep_rate"))


def _clean_name(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "")


def _qad_plan(linears: dict[str, Any]) -> NVFP4QADPlan:
    from fastvideo.layers.quantization.nvfp4_qad import NVFP4QADPlan

    return NVFP4QADPlan(
        quantize_attention=bool(linears.get("attention", True)),
        quantize_gate=bool(linears.get("gate", True)),
        quantize_ffn=bool(linears.get("ffn", True)),
        skip_blocks=tuple(int(b) for b in linears.get("skip_blocks", ())),
    )


def _fp4_numerics(attention: dict[str, Any]) -> FP4AttentionNumerics:
    from fastvideo.attention.backends.fp4_vsa_qat import FP4AttentionNumerics

    floor = attention.get("first_block_max_floor")
    return FP4AttentionNumerics(
        quantize=True,
        two_level_p=bool(attention.get("two_level_p", False)),
        smooth_k=bool(attention.get("smooth_k", False)),
        first_block_max_floor=None if floor is None else float(floor),
    )


def _scheduler(shift: float, sigmas: torch.Tensor, device: torch.device) -> Any:
    from fastvideo.models.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(sigmas=sigmas, device=device)
    return scheduler


class MiniMaxH3OmniRefPDDModel(ModelBase):
    """Teacher or QAD student for per-forward regression on the OmniRef PDD ladder."""

    _transformer_cls_name = "MiniMaxH3Transformer3DModel"
    _transformer_module_type = "transformer_ref"
    _attention_backend = "VIDEO_SPARSE_ATTN_H3"

    def __init__(
        self,
        *,
        init_from: str,
        training_config: TrainingConfig,
        trainable: bool = True,
        enable_gradient_checkpointing_type: str | None = None,
        trainable_patterns: str = DEFAULT_TRAINABLE,
        qad: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        frozen_bf16: bool = False,
    ) -> None:
        super().__init__(trainable=trainable, attention_backend=self._attention_backend)
        # A frozen role may keep bf16 masters (the checkpoint's dtype): compute is bf16 either way, so outputs are
        # bit-identical at half the memory.
        self._frozen_bf16 = bool(frozen_bf16)
        if training_config.pipeline_config is None:
            raise ValueError("MiniMaxH3OmniRefPDDModel requires a resolved MiniMax-H3 pipeline config")
        if str(training_config.dit_precision) != "fp32" and trainable:
            raise ValueError("QAD needs fp32 master weights (training.dit_precision: fp32); BF16 masters "
                             "round away updates at QAD learning rates")
        self.contract = self._read_contract(init_from)
        self._check_tile()
        # Inference keeps proj_in/out, audio_proj_in/out and the time embedder in FP32; FSDP mixed precision would
        # compute them in BF16 and the harness would no longer be the deployed operating point (E1: -7.6% v_rel at
        # forward 0). They are frozen here, so they stay FP32 and replicated outside FSDP.
        dit_config = training_config.pipeline_config.dit_config
        dit_config.uniform_parameter_dtype = False  # type: ignore[attr-defined]
        dit_config.replicate_fp32_modules = True  # type: ignore[attr-defined]
        self._init_from = str(init_from)
        self.training_config = training_config
        self.qad_config = dict(qad or {})
        self.data_config = dict(data or {})
        with self._load_precision(trainable):
            self.transformer = load_module_from_path(
                model_path=self._init_from,
                module_type=self._transformer_module_type,
                training_config=training_config,
                override_transformer_cls_name=self._transformer_cls_name,
                attention_backend=self.attention_backend,
            )
        checkpointing = resolve_checkpointing_type(enable_gradient_checkpointing_type, training_config)
        if trainable and checkpointing:
            self.transformer = apply_activation_checkpointing(self.transformer, checkpointing_type=checkpointing)
        self.num_trainable = self._apply_trainable(trainable_patterns if trainable else None)
        self._check_fp32_modules_frozen()
        self.patch_size = tuple(int(v) for v in self.transformer.patch_size)
        self._plan: Any = None
        self._vsa_builder: Any = None
        self.qad_linears: dict[str, Any] = {}
        self.fp4_numerics: Any = None
        self.provisional_rows = 0
        self.amax_sha256 = ""
        self.eval_rows: list[Any] = []
        self.train_rows: list[Any] = []
        if self.qad_config.get("enabled", False):
            self._install_qad()
        self.dataloader: Any = None
        self.start_step = 0

    @contextlib.contextmanager
    def _load_precision(self, trainable: bool) -> Iterator[None]:
        if trainable or not self._frozen_bf16:
            yield
            return
        config = self.training_config
        pipeline_config = config.pipeline_config
        saved = (config.dit_precision, pipeline_config.dit_precision)
        config.dit_precision = pipeline_config.dit_precision = "bf16"
        try:
            yield
        finally:
            config.dit_precision, pipeline_config.dit_precision = saved

    def _read_contract(self, model_path: str) -> Any:
        return PDDContract.read(model_path)

    def _check_tile(self) -> None:
        if self.contract.vsa_tile_size != 128:
            raise ValueError(f"the FP4 VSA emulator models tile 128; this export uses {self.contract.vsa_tile_size}")

    def load_row(self, spec: Any) -> PreparedRow:
        from fastvideo.train.models.minimax_h3.omniref_data import read_row

        return self.prepare(spec, read_row(spec.parquet))

    def _apply_trainable(self, pattern: str | None) -> int:
        regex = re.compile(pattern) if pattern else None
        count = 0
        for name, parameter in self.transformer.named_parameters():
            wanted = regex is not None and regex.search(_clean_name(name)) is not None
            parameter.requires_grad_(wanted)
            count += parameter.numel() if wanted else 0
        self.transformer.train(regex is not None)
        if regex is not None and count == 0:
            raise ValueError(f"trainable_patterns {pattern!r} matched no parameters")
        return count

    def _check_fp32_modules_frozen(self) -> None:
        """FP32 boundary modules are replicated outside FSDP: training them would desynchronize the ranks."""
        selector = getattr(self.transformer, "_get_parameter_dtype", None)
        for name, parameter in self.transformer.named_parameters():
            clean = _clean_name(name)
            if callable(selector) and selector(clean, torch.bfloat16) == torch.float32:
                if parameter.requires_grad:
                    raise ValueError(f"{clean} is an FP32 replicated module and must stay frozen")
                if parameter.dtype != torch.float32:
                    raise ValueError(f"{clean} should be FP32 (as inference), got {parameter.dtype}")

    def _install_qad(self) -> None:
        from fastvideo.attention.backends.fp4_vsa_qat import FP4AttentionNumerics, install_fp4_vsa_attention
        from fastvideo.layers.quantization.nvfp4_qad import install_nvfp4_qad, load_amax_table

        linears = dict(self.qad_config.get("linears") or {})
        if linears.get("enabled", True):
            amax_path = linears.get("amax_json")
            table = load_amax_table(amax_path) if amax_path else None
            if amax_path:
                self.amax_sha256 = _pin_amax(amax_path, linears.get("amax_sha256"),
                                             self.training_config.checkpoint.output_dir)
            plan = _qad_plan(linears)
            # Smoke tests only: without Stage A's table, max-calibrate the FFN scales on a few rows at step 0.
            self.provisional_rows = int(linears.get("provisional_calibration_rows", 0))
            if table is None and self.provisional_rows <= 0:
                raise ValueError("qad.linears.amax_json (Stage A calibration) is required")
            self.qad_linears = install_nvfp4_qad(self.transformer, table, plan, allow_uncalibrated=table is None)
        attention = dict(self.qad_config.get("fp4_attention") or {})
        if attention.get("enabled", True):
            self.fp4_numerics = _fp4_numerics(attention)
        elif self._trainable:
            # Tile 128 has no other grad-capable kernel: train through the emulator with exact softmax.
            self.fp4_numerics = FP4AttentionNumerics(quantize=False)
        install_fp4_vsa_attention(self.transformer, self.fp4_numerics)
        logger.info("OmniRef QAD student: %d NVFP4 QAD linears, attention %s, %.2fB trainable parameters",
                    len(self.qad_linears), self.fp4_numerics, self.num_trainable / 1e9)

    @contextlib.contextmanager
    def quantization(self, *, linears: bool = True, attention: bool = True) -> Iterator[None]:
        """Temporarily toggle the student's fake quantization (all off = the teacher's numerics)."""
        from fastvideo.attention.backends.fp4_vsa_qat import install_fp4_vsa_attention
        from fastvideo.layers.quantization.nvfp4_qad import set_nvfp4_qad_enabled

        set_nvfp4_qad_enabled(self.qad_linears, linears)
        if not attention:
            install_fp4_vsa_attention(self.transformer, None)
        try:
            yield
        finally:
            set_nvfp4_qad_enabled(self.qad_linears, True)
            install_fp4_vsa_attention(self.transformer, self.fp4_numerics)

    def init_preprocessors(self, training_config: TrainingConfig) -> None:
        from fastvideo.train.models.minimax_h3.omniref_data import (
            OMNIREF_CASES,
            interleave_by_group,
            limit_frames,
            load_eval_rows,
            load_manifest_groups,
            select_rows,
            top_up_eval_rows,
        )

        cfg = self.data_config
        cases = tuple(cfg.get("cases", OMNIREF_CASES))
        resolutions = tuple(cfg.get("eval_resolutions", ("480p", )))
        eval_per_group = cfg.get("eval_per_group", 2)
        eval_max_frames = int(cfg.get("eval_max_frames", 0))
        eval_rows = load_eval_rows(cfg["eval_manifest"], cases, resolutions, eval_per_group, eval_max_frames)
        groups = load_manifest_groups(list(cfg["manifests"]), cases, int(cfg.get("max_frames", 243)))
        missing = sorted(set(cases) - {case for case, _ in groups})
        if missing:
            logger.warning("OmniRef cases with no rows in the given manifests: %s", missing)
        if isinstance(eval_per_group, dict):
            # More held-out rows than the eval manifest holds: draw them before the training plan, under its length cap.
            eval_groups = limit_frames({
                key: entries
                for key, entries in groups.items() if key[1] in resolutions
            }, eval_max_frames)
            eval_rows = top_up_eval_rows(eval_rows, eval_groups, int(cfg.get("eval_seed", 20261008)),
                                         dict(eval_per_group))
        else:
            eval_rows = interleave_by_group(eval_rows)
        plan = select_rows(groups, int(cfg.get("seed", 20261007)), dict(cfg.get("per_group", {"480p": 400})),
                           frozenset(row.source for row in eval_rows))
        if int(cfg.get("max_train_rows", 0)) > 0:  # smoke tests: overfit a few rows
            plan = plan[:int(cfg["max_train_rows"])]
        self._bind_rows(plan, eval_rows, training_config)
        counts = Counter(f"{row.case}/{row.resolution}" for row in plan)
        logger.info("OmniRef QAD rows: %d train (%s), %d held-out eval", len(plan), dict(sorted(counts.items())),
                    len(eval_rows))

    def _bind_rows(self, train_rows: list[Any], eval_rows: list[Any], training_config: TrainingConfig) -> None:
        from fastvideo.train.models.minimax_h3.omniref_data import RowStream

        world = get_world_group()
        sp_size = int(training_config.distributed.sp_size or 1)
        self.eval_rows, self.train_rows = eval_rows, train_rows
        self.dataloader = RowStream(
            train_rows,
            dp_rank=world.rank // sp_size,
            dp_size=world.world_size // sp_size,
            seed=int(training_config.data.seed or 0),
        )

    def _shifts(self) -> dict[str, float]:
        return {"video": self.contract.video_shift, "audio": self.contract.audio_shift}

    @property
    def plan(self) -> Any:
        if self._plan is None:
            from fastvideo.layers.pdd import PDDModalitySchedule, build_pdd_sampling_plan

            schedules = {name: PDDModalitySchedule(shift=shift) for name, shift in self._shifts().items()}
            self._plan = build_pdd_sampling_plan(self.contract.pdd_step_indices, schedules, device=self.device)
        return self._plan

    @property
    def num_rungs(self) -> int:
        return int(self.plan.num_steps)

    def schedulers(self, prepared: PreparedRow | None = None) -> tuple[Any, Any]:
        """Fresh video/audio schedulers on the PDD node sigmas (as the denoising stage sets them)."""
        video, audio = (_scheduler(shift, self.plan.node_sigmas[name].to(torch.float32), self.device)
                        for name, shift in self._shifts().items())
        return video, audio

    def prepare(self, spec: Any, row: dict[str, Any]) -> PreparedRow:
        from fastvideo.train.models.minimax_h3.omniref_data import prepare_row

        start = (float(self.plan.node_sigmas["video"][0]), float(self.plan.node_sigmas["audio"][0]))
        return prepare_row(
            spec,
            row,
            patch_size=self.patch_size,
            latent_channels=24,
            audio_channels=32,
            pdd_start_sigmas=start,
            device=self.device,
        )

    def _metadata(self, prepared: PreparedRow, rung: int) -> Any:
        from fastvideo.pipelines.basic.minimax_h3.stages.minimax_h3_denoising import (
            _h3_vsa_ref2va_segments,
            _h3_vsa_single_region_segments,
        )

        keep = self.contract.vsa_ref_keep_rate
        segments = (_h3_vsa_single_region_segments(prepared.layout, self.patch_size)
                    if keep is None else _h3_vsa_ref2va_segments(prepared.layout, self.patch_size))
        return self._build_vsa_metadata(rung, segments, ref_keep_rate=keep)

    def _build_vsa_metadata(self, rung: int, segments: Any, *, ref_keep_rate: float | None = None) -> Any:
        from fastvideo.attention.backends.video_sparse_attn_h3 import MiniMaxH3VSAMetadataBuilder

        if self._vsa_builder is None:
            self._vsa_builder = MiniMaxH3VSAMetadataBuilder()
        return self._vsa_builder.build(
            current_timestep=rung,
            patch_size=self.patch_size,
            VSA_sparsity=self.contract.vsa_sparsity,
            packed_segments=segments,
            device=self.device,
            exempt=True,
            dense_layers=(),
            tile_size=self.contract.vsa_tile_size,
            ref_keep_rate=ref_keep_rate,
        )

    def _row_timesteps(self, prepared: PreparedRow, rung: int, timesteps: tuple[Any, Any]) -> tuple[Any, Any]:
        from fastvideo.pipelines.basic.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, build_row_timesteps

        video_t, audio_t = float(timesteps[0][rung].item()), float(timesteps[1][rung].item())
        unique, inverse = build_row_timesteps(
            prepared.layout,
            video_timestep=video_t,
            audio_timestep=audio_t,
            condition_video_timestep=max(video_t, MINIMAX_H3_KEYFRAME_NOISE_AUG),
            condition_audio_timestep=1.0,
        )
        return unique.to(self.device), inverse.to(self.device)

    @contextlib.contextmanager
    def rung_scope(self, prepared: PreparedRow, rung: int, timesteps: tuple[Any, Any]) -> Iterator[Any]:
        """Forward context of PDD forward ``rung``; keep backward inside it (activation recompute reads it)."""
        row_timesteps = self._row_timesteps(prepared, rung, timesteps)
        fusion = self.transformer.fuse_pdd_block(*self.plan.block(rung), self.plan.integration_weights, torch.float32)
        with fusion, set_forward_context(current_timestep=rung, attn_metadata=self._metadata(prepared, rung)):
            yield row_timesteps

    def forward_rung(self, prepared: PreparedRow, video: torch.Tensor, audio: torch.Tensor,
                     row_timesteps: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed velocities ``([Lv, Cv], [La, Ca])`` for one forward; call inside ``rung_scope``."""
        layout = prepared.layout
        device = self.device
        # No autocast: like inference, the transformer casts its inputs to each weight's dtype (BF16 under
        # FSDP mixed precision), so Q/K/V reach attention in BF16 exactly as on the deployed path. Autocast
        # would run RMSNorm/RoPE in fp32 and change what the FP4 quantizers see.
        video_v, audio_v = self.transformer(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=prepared.prompt_embeds,
            timestep=row_timesteps[0],
            timestep_indices=row_timesteps[1],
            token_tags=layout.token_tags.to(device),
            position_ids=layout.position_ids.to(device),
            video_indices=layout.video_indices.to(device),
            audio_indices=layout.audio_indices.to(device),
            text_indices=layout.text_indices.to(device),
        )
        return video_v[0], audio_v[0]

    def prepare_batch(self, raw_batch: dict[str, Any], **kwargs: Any) -> Any:  # noqa: D102
        raise NotImplementedError("use prepare() + rung_scope() + forward_rung()")

    def add_noise(self, clean_latents: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("PDD rungs start from the generator's noise; see prepare()")

    def predict_noise(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("use forward_rung()")

    def backward(self, loss: torch.Tensor, ctx: Any, *, grad_accum_rounds: int) -> None:
        raise NotImplementedError("the PDD QAD method backpropagates inside rung_scope()")

    def sp_group(self) -> Any:
        return get_sp_group()


def _pin_amax(path: str, expected_sha256: str | None, output_dir: str) -> str:
    """Check the calibration table's sha256 (when pinned) and keep a copy next to the run's checkpoints.

    QAD learns around these fixed FFN scales, so a run must never pick up a table that was rewritten in place.
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"{path} has sha256 {digest}, but the config pins {expected_sha256}")
    if output_dir and get_world_group().rank == 0:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, Path(output_dir) / f"amax-{digest[:12]}.json")
    logger.info("NVFP4 calibration table %s sha256 %s", path, digest)
    return digest


__all__ = ["DEFAULT_TRAINABLE", "MiniMaxH3OmniRefPDDModel", "PDDContract"]
