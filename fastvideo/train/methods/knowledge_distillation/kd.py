# SPDX-License-Identifier: Apache-2.0
"""Knowledge Distillation method for ODE-init training.

Trains a student model with MSE loss to reproduce a teacher model's multi-step ODE denoising trajectories. The
resulting checkpoint (exported via dcp_to_diffusers) serves as the ``ode_init`` weight initialization for downstream
Self-Forcing training.

Teacher path generation is cached to disk so it only runs once. Interrupted generation resumes from the last
completed sample.

Typical YAML::

    models:
      student:
        _target_: fastvideo.train.models.wan.WanModel
        init_from: Wan-AI/Wan2.1-T2V-1.3B-Diffusers
        trainable: true
      teacher:           # omit once cache is complete
        _target_: fastvideo.train.models.wan.WanModel
        init_from: Wan-AI/Wan2.1-T2V-14B-Diffusers
        trainable: false
        disable_custom_init_weights: true

    method:
      _target_: fastvideo.train.methods.knowledge_distillation.kd.KDMethod
      teacher_path_cache: /data/kd_cache/wan14b_4step
      t_list: [999, 937, 833, 624, 0]   # integer timesteps
      student_sample_steps: 4
      teacher_guidance_scale: 1.0
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from tqdm import tqdm

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset

from fastvideo.dataset.parquet_dataset_map_style import DP_SP_BatchSampler
from fastvideo.distributed import (get_sp_group, get_sp_world_size, get_world_group, get_world_rank, get_world_size)
from fastvideo.models.schedulers.scheduling_self_forcing_flow_match import SelfForcingFlowMatchScheduler
from fastvideo.models.utils import pred_noise_to_pred_video
from fastvideo.train.methods.base import LogScalar, TrainingMethod
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.optimizer import build_optimizer_and_scheduler

logger = logging.getLogger(__name__)

_COMPLETE_SENTINEL = "COMPLETE"
_METADATA_FILE = "metadata.json"

_StepResult = tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


class _KDPathCache:
    """KD teacher-path on-disk cache.

    ``<cache_dir>/metadata.json`` is written before generation starts, ``samples/%08d.pt`` holds one file per source
    dataset sample, and ``COMPLETE`` is written only when all samples are done. Each ``.pt`` file contains::

        {
            "trajectory_latents":   Tensor[S, T, C, H, W],  # all S teacher steps
            "trajectory_timesteps": Tensor[S],               # int64
            "real":                 Tensor[T, C, H, W],
            "text_embedding":       Tensor[L, D],
            "text_attention_mask":  Tensor[L],
        }

    The full teacher trajectory is stored so that ``t_list`` can be changed without regenerating the cache; training
    subsamples it to the student timesteps. ``real`` is the teacher's final clean x0 prediction after all ODE steps.
    All latents are in permuted ``[T, C, H, W]`` format (not ``[C, T, H, W]``).
    """

    @staticmethod
    def is_complete(cache_dir: str) -> bool:
        return (Path(cache_dir) / _COMPLETE_SENTINEL).exists()

    @staticmethod
    def validate_or_create_metadata(cache_dir: str, teacher_id: str, teacher_inference_steps: int, total_samples: int,
                                    source_data_path: str) -> None:
        """Write metadata if absent; raise if present but mismatched."""
        if get_world_rank() == 0:
            meta_path = Path(cache_dir) / _METADATA_FILE
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            if meta_path.exists():
                stored = json.loads(meta_path.read_text())
                if stored.get("teacher") != teacher_id:
                    raise ValueError(f"Cache teacher {stored['teacher']!r} != config teacher {teacher_id!r}. "
                                     f"Delete {cache_dir} and re-run.")
                if stored.get("teacher_inference_steps") != teacher_inference_steps:
                    raise ValueError(f"Cache teacher_inference_steps {stored['teacher_inference_steps']} != config "
                                     f"{teacher_inference_steps}. Delete {cache_dir} and re-run.")
            else:
                meta = {
                    "total_samples": total_samples,
                    "teacher": teacher_id,
                    "teacher_inference_steps": teacher_inference_steps,
                    "source_data_path": source_data_path,
                }
                meta_path.write_text(json.dumps(meta, indent=2))
        _barrier()

    @staticmethod
    def find_missing(cache_dir: str, total_samples: int) -> list[int]:
        """Return sorted list of sample indices not yet on disk."""
        samples_dir = Path(cache_dir) / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        existing = {int(f.stem) for f in samples_dir.glob("*.pt")}
        return [i for i in range(total_samples) if i not in existing]

    @staticmethod
    def mark_complete(cache_dir: str) -> None:
        if get_world_rank() == 0:
            (Path(cache_dir) / _COMPLETE_SENTINEL).touch()
        _barrier()


class _KDPathDataset(Dataset):
    """Reads per-sample ``.pt`` files from a completed KD cache (see :class:`_KDPathCache` for the keys)."""

    def __init__(self, cache_dir: str) -> None:
        self._samples_dir = Path(cache_dir) / "samples"
        self._total = int(json.loads((Path(cache_dir) / _METADATA_FILE).read_text())["total_samples"])

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return torch.load(self._samples_dir / f"{idx:08d}.pt", weights_only=True, map_location="cpu")


class _KDDataLoaderWrapper:
    """Wraps the parquet dataloader initially; activates to KD cache after generation.

    The builder captures ``student.dataloader`` after ``KDMethod.__init__`` runs, so this wrapper is the stored value.
    The trainer calls ``on_train_start()`` before iterating, so by the time ``__iter__`` is called the wrapper has
    been activated and yields from the KD cache dataloader.
    """

    def __init__(self, source_loader: Any) -> None:
        self._source = source_loader
        self._active: Any = None

    def activate(self, cache_dir: str, batch_size: int, num_workers: int, seed: int) -> None:
        from torchdata.stateful_dataloader import StatefulDataLoader
        from fastvideo.platforms import current_platform

        dataset = _KDPathDataset(cache_dir)
        sampler = DP_SP_BatchSampler(batch_size=batch_size,
                                     dataset_size=len(dataset),
                                     num_sp_groups=get_world_size() // get_sp_world_size(),
                                     sp_world_size=get_sp_world_size(),
                                     global_rank=get_world_rank(),
                                     drop_last=True,
                                     seed=seed)
        self._active = StatefulDataLoader(dataset,
                                          batch_sampler=sampler,
                                          collate_fn=_kd_collate,
                                          num_workers=num_workers,
                                          pin_memory=True,
                                          pin_memory_device=current_platform.device_name,
                                          persistent_workers=num_workers > 0)

    def __iter__(self):
        if self._active is None:
            raise RuntimeError("_KDDataLoaderWrapper has not been activated. Ensure on_train_start() "
                               "completed successfully.")
        return iter(self._active)

    def state_dict(self):
        return self._active.state_dict() if hasattr(self._active, "state_dict") else {}

    def load_state_dict(self, state: dict) -> None:
        if hasattr(self._active, "load_state_dict"):
            self._active.load_state_dict(state)


def _kd_collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack a list of per-sample dicts into a batched dict."""
    return {k: torch.stack([s[k] for s in samples]) for k in samples[0]}


class KDMethod(TrainingMethod):
    """Knowledge Distillation training method.

    Trains the student with MSE loss on teacher ODE trajectories cached to ``method_config.teacher_path_cache``.

    Roles:
        - ``student`` (required, trainable): the model being distilled.
        - ``teacher`` (optional, non-trainable): used to generate the cache on first run; freed from GPU memory
          afterwards. If the cache is incomplete and no teacher is configured, training start raises.
    """

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        if "student" not in role_models:
            raise ValueError("KDMethod requires role 'student'")
        if not self.student._trainable:
            raise ValueError("KDMethod requires student to be trainable")

        mcfg = self.method_config
        raw_t_list = mcfg.get("t_list")
        if not isinstance(raw_t_list, list) or not raw_t_list:
            raise ValueError("method_config.t_list must be a non-empty list of integer timestep values, e.g. "
                             "[999, 937, 833, 624, 0]")
        self._t_list: list[int] = [int(t) for t in raw_t_list]
        raw_steps = mcfg.get("student_sample_steps")
        self._num_steps: int = len(self._t_list) - 1 if raw_steps is None else int(raw_steps)
        if len(self._t_list) != self._num_steps + 1:
            raise ValueError(f"len(t_list)={len(self._t_list)} must equal student_sample_steps+1={self._num_steps + 1}")
        cache_dir = mcfg.get("teacher_path_cache")
        if not cache_dir:
            raise ValueError("method_config.teacher_path_cache must be set")
        self._cache_dir: str = str(cache_dir)
        self._teacher_guidance_scale: float = float(mcfg.get("teacher_guidance_scale", 1.0))
        self._teacher_inference_steps: int = int(mcfg.get("teacher_inference_steps", 48))

        self.teacher: ModelBase | None = role_models.get("teacher")
        if self.teacher is not None and getattr(self.teacher, "_trainable", False):
            raise ValueError("KDMethod requires teacher to be non-trainable (set trainable: false in models.teacher)")

        # Wrap the parquet dataloader that init_preprocessors builds, so it can be swapped after generation.
        self.student.init_preprocessors(self.training_config)
        self._source_loader = self.student.dataloader
        self._kd_wrapper = _KDDataLoaderWrapper(self._source_loader)
        self.student.dataloader = self._kd_wrapper  # builder captures this

        tc = self.training_config
        self._flow_shift = float(getattr(tc.pipeline_config, "flow_shift", 0.0) or 0.0)
        # For sigma lookups: num_inference_steps=1000 gives a dense grid accurate for any t.
        self._sf_scheduler = self._make_scheduler(1000)

        student_lr = float(tc.optimizer.learning_rate)
        if student_lr <= 0.0:
            raise ValueError("training.optimizer.learning_rate must be > 0")
        self._student_optimizer, self._student_lr_scheduler = build_optimizer_and_scheduler(
            params=[p for p in self.student.transformer.parameters() if p.requires_grad],
            optimizer_config=tc.optimizer,
            loop_config=tc.loop,
            learning_rate=student_lr,
            betas=tc.optimizer.betas,
            scheduler_name=str(tc.optimizer.lr_scheduler))

    def _make_scheduler(self, num_inference_steps: int) -> SelfForcingFlowMatchScheduler:
        return SelfForcingFlowMatchScheduler(num_inference_steps=num_inference_steps,
                                             num_train_timesteps=int(self.student.num_train_timesteps),
                                             shift=self._flow_shift,
                                             sigma_min=0.0,
                                             extra_one_step=True,
                                             training=False)

    @property
    def _optimizer_dict(self) -> dict[str, Any]:
        return {"student": self._student_optimizer}

    @property
    def _lr_scheduler_dict(self) -> dict[str, Any]:
        return {"student": self._student_lr_scheduler}

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        return [self._student_optimizer]

    def get_lr_schedulers(self, iteration: int) -> list[Any]:
        return [self._student_lr_scheduler]

    def on_train_start(self) -> None:
        super().on_train_start()  # sets CUDA RNG, calls student.on_train_start()

        if not _KDPathCache.is_complete(self._cache_dir):
            if self.teacher is None:
                raise RuntimeError(f"teacher_path_cache at {self._cache_dir!r} is incomplete and no teacher model is "
                                   "configured. Add a 'teacher' entry under 'models:' in the YAML or provide a "
                                   "complete cache directory.")
            # Prepare teacher for inference (world_group needed for negative conditioning setup).
            self.teacher.world_group = get_world_group()
            self.teacher.sp_group = get_sp_group()
            self.teacher.on_train_start()
            # The teacher doesn't call init_preprocessors() (non-trainable), so its VAE is None. Both models use the
            # same Wan VAE constants (latents_mean / latents_std), so sharing the student's is safe.
            if getattr(self.teacher, "vae", None) is None:
                self.teacher.vae = self.student.vae

            source_dataset = self._source_loader.dataset
            total = sum(source_dataset.lengths)
            _KDPathCache.validate_or_create_metadata(self._cache_dir, getattr(self.teacher, "_init_from", "unknown"),
                                                     self._teacher_inference_steps, total,
                                                     str(getattr(self.training_config.data, "data_path", "")))
            missing = _KDPathCache.find_missing(self._cache_dir, total)
            if missing:
                logger.info("Generating KD teacher paths: %d/%d samples missing. "
                            "Cache: %s", len(missing), total, self._cache_dir)
                self._generate_paths(source_dataset, missing, total)
            _KDPathCache.mark_complete(self._cache_dir)
            logger.info("KD cache complete: %s", self._cache_dir)

        # Free teacher from GPU memory — not needed after cache is built.
        if self.teacher is not None:
            del self.teacher
            self.teacher = None
            self._role_models.pop("teacher", None)
            if "teacher" in self.role_modules:
                del self.role_modules["teacher"]
            torch.cuda.empty_cache()
            _barrier()

        data = self.training_config.data
        self._kd_wrapper.activate(self._cache_dir, int(data.train_batch_size), int(data.dataloader_num_workers),
                                  int(data.seed))

        # t_list must be a subset of the cached trajectory timesteps; single_train_step uses the lookup table.
        traj_ts = _KDPathDataset(self._cache_dir)[0]["trajectory_timesteps"].tolist()
        t_to_idx = {int(t): i for i, t in enumerate(traj_ts)}
        missing_ts = [t for t in self._t_list[:-1] if t not in t_to_idx]
        if missing_ts:
            raise ValueError(f"t_list timesteps {missing_ts} are not present in the cached "
                             f"trajectory timesteps.\nCached: {traj_ts}\n"
                             f"Adjust t_list to use a subset of the cached timesteps.")
        self._t_to_traj_idx: dict[int, int] = {t: t_to_idx[t] for t in self._t_list[:-1]}
        logger.info("t_list → trajectory indices: %s", self._t_to_traj_idx)

    def _generate_paths(self, source_dataset: Any, missing: list[int], total: int) -> None:
        """Generate and cache teacher ODE paths for all missing indices.

        All ranks participate in each teacher forward pass (required by FSDP). Only rank 0 writes files. A
        dist.barrier() follows each save to keep ranks in sync.
        """
        missing_set = set(missing)
        samples_dir = Path(self._cache_dir) / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        is_main = get_world_rank() == 0
        pbar = tqdm(total=len(missing), desc="Generating KD cache", disable=not is_main, unit="sample")
        for global_idx in range(total):
            if global_idx not in missing_set:
                continue  # all ranks skip together — no FSDP divergence
            raw = source_dataset.__getitems__([global_idx])
            raw = {k: v.to(self.student.device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
            with torch.no_grad():
                traj_latents, traj_timesteps, real = self._teacher_ode_rollout(raw)
            if is_main:
                sample = {
                    "trajectory_latents": traj_latents.cpu(),
                    "trajectory_timesteps": traj_timesteps.cpu(),
                    "real": real.cpu(),
                    "text_embedding": raw["text_embedding"][0].cpu(),
                    "text_attention_mask": raw["text_attention_mask"][0].cpu(),
                }
                torch.save(sample, samples_dir / f"{global_idx:08d}.pt")
                pbar.update(1)
            _barrier()
        pbar.close()

    def _teacher_ode_rollout(self, raw_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the teacher's ``teacher_inference_steps`` ODE steps and return the full trajectory.

        Every intermediate state is kept so the cache is independent of ``t_list``; subsampling happens at training.

        Returns:
            trajectory_latents:   ``[S, T, C, H, W]`` — state before each step
            trajectory_timesteps: ``[S]`` int64 — teacher timestep at each state
            real:                 ``[T, C, H, W]`` — teacher's final clean x0
        """
        assert self.teacher is not None
        device = self.student.device
        # bf16 is required by FlashAttention and is consistent with training
        # precision. Models load as float32 but inference always runs in bf16.
        dtype = torch.bfloat16
        training_batch = self.teacher.prepare_batch(raw_batch, generator=self.cuda_generator, latents_source="data")
        latents = training_batch.latents.to(dtype)  # [1, T, C, H, W]
        B, T = latents.shape[:2]
        teacher_t_list = [int(t.item()) for t in self._make_scheduler(self._teacher_inference_steps).timesteps]

        # Start from pure noise at the highest teacher timestep; the scheduler may upcast to fp32.
        noise = torch.randn(latents.shape, device=device, dtype=dtype, generator=self.cuda_generator)
        t0 = torch.full((B * T, ), teacher_t_list[0], device=device, dtype=torch.float32)
        x = self._sf_scheduler.add_noise(latents.flatten(0, 1), noise.flatten(0, 1), t0).unflatten(0, (B, T)).to(dtype)

        traj_states: list[torch.Tensor] = []  # state before each step, each [T, C, H, W]
        pred_x0: torch.Tensor | None = None
        for t_cur, t_next in zip(teacher_t_list, teacher_t_list[1:] + [0], strict=True):
            traj_states.append(x.squeeze(0).clone())
            timestep = torch.full((B, ), t_cur, device=device, dtype=torch.float32)
            training_batch.timesteps = timestep
            pred_x0 = self._predict_x0(self.teacher, x, timestep, timestep.unsqueeze(1).expand(B, T), training_batch)
            if t_next > 0:
                sigma_cur = self._timestep_to_sigma(t_cur, B * T, device)
                sigma_next = self._timestep_to_sigma(t_next, B * T, device)
                p_flat = pred_x0.flatten(0, 1)
                eps = (x.flatten(0, 1) - (1.0 - sigma_cur) * p_flat) / sigma_cur.clamp_min(1e-8)
                x = ((1.0 - sigma_next) * p_flat + sigma_next * eps).unflatten(0, (B, T)).to(dtype)
        assert pred_x0 is not None, "teacher_t_list must have at least one step"
        return torch.stack(traj_states), torch.tensor(teacher_t_list, dtype=torch.long), pred_x0.squeeze(0)

    def _predict_x0(self, model: ModelBase, noisy: torch.Tensor, timestep: torch.Tensor,
                    per_frame_timestep: torch.Tensor, training_batch: Any) -> torch.Tensor:
        pred_noise = model.predict_noise(noisy, timestep, training_batch, conditional=True, attn_kind="dense")
        return pred_noise_to_pred_video(pred_noise=pred_noise.flatten(0, 1),
                                        noise_input_latent=noisy.flatten(0, 1),
                                        timestep=per_frame_timestep,
                                        scheduler=self._sf_scheduler).unflatten(0, noisy.shape[:2])

    def _timestep_to_sigma(self, timestep_val: int, numel: int, device: torch.device) -> torch.Tensor:
        """Return sigma for a scalar timestep value, broadcast to [numel, 1, 1, 1]."""
        sigmas = self._sf_scheduler.sigmas.to(device=device, dtype=torch.float32)
        timesteps = self._sf_scheduler.timesteps.to(device=device, dtype=torch.float32)
        idx = torch.argmin((timesteps - float(timestep_val)).abs())
        return sigmas[idx].expand(numel).reshape(numel, 1, 1, 1)

    def single_train_step(self,
                          batch: dict[str, Any],
                          iteration: int,
                          *,
                          current_vsa_sparsity: float = 0.0) -> _StepResult:
        # batch keys: trajectory_latents [B, S, T, C, H, W], trajectory_timesteps [B, S], real [B, T, C, H, W],
        #             text_embedding [B, L, D], text_attention_mask [B, L]
        device, dtype = self.student.device, batch["real"].dtype
        step_i = int(torch.randint(0, self._num_steps, (1, ), generator=self.cuda_generator).item())
        t = self._t_list[step_i]
        noisy_input = batch["trajectory_latents"][:, self._t_to_traj_idx[t]].to(device, dtype=dtype)
        B, T = noisy_input.shape[:2]
        timestep = torch.full((B, ), float(t), device=device, dtype=torch.float32)
        return self._kd_step(batch, noisy_input, timestep,
                             timestep.unsqueeze(1).expand(B, T), current_vsa_sparsity, {"kd_step_idx": float(step_i)})

    def _kd_step(self, batch: dict[str, Any], noisy_input: torch.Tensor, timestep: torch.Tensor,
                 per_frame_timestep: torch.Tensor, current_vsa_sparsity: float, metrics: dict) -> _StepResult:
        """MSE of the student's x0 at ``noisy_input`` against the teacher's cached ``real``."""
        device, dtype = self.student.device, batch["real"].dtype
        target_x0 = batch["real"].to(device, dtype=dtype)  # [B, T, C, H, W]
        # prepare_batch sets up text conditioning and attention metadata from a proxy batch that passes "real" as
        # vae_latent in the [B, C, T, H, W] format it expects; the KD input and timestep replace its own below.
        proxy_batch = {
            "vae_latent": target_x0.permute(0, 2, 1, 3, 4),
            "text_embedding": batch["text_embedding"].to(device, dtype=dtype),
            "text_attention_mask": batch["text_attention_mask"].to(device, dtype=dtype),
        }
        training_batch = self.student.prepare_batch(proxy_batch,
                                                    generator=self.cuda_generator,
                                                    current_vsa_sparsity=current_vsa_sparsity,
                                                    latents_source="data")
        training_batch.timesteps = timestep
        pred_x0 = self._predict_x0(self.student, noisy_input, timestep, per_frame_timestep, training_batch)
        loss = 0.5 * F.mse_loss(pred_x0.float(), target_x0.float())
        backward_ctx = (training_batch.timesteps, training_batch.attn_metadata)
        return {"total_loss": loss, "kd_loss": loss}, {"_fv_backward": backward_ctx}, metrics

    def backward(self,
                 loss_map: dict[str, torch.Tensor],
                 outputs: dict[str, Any],
                 *,
                 grad_accum_rounds: int = 1) -> None:
        grad_accum_rounds = max(1, int(grad_accum_rounds))
        ctx = outputs.get("_fv_backward")
        if ctx is None:
            super().backward(loss_map, outputs, grad_accum_rounds=grad_accum_rounds)
        else:
            self.student.backward(loss_map["total_loss"], ctx, grad_accum_rounds=grad_accum_rounds)


class KDCausalMethod(KDMethod):
    """KD for causal Wan: per-frame block-quantized timestep sampling.

    Identical to :class:`KDMethod` except ``single_train_step`` samples a **per-frame** denoising step index
    (block-quantized to groups of ``num_frames_per_block`` frames) instead of one index per batch. This matches the
    legacy ``ODEInitTrainingPipeline`` training scheme required by causal / streaming student models.

    Additional YAML field under ``method``::

        num_frames_per_block: 3   # frames sharing the same noise level
    """

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        self._num_frames_per_block: int = int(self.method_config.get("num_frames_per_block", 3))
        if self._num_frames_per_block < 1:
            raise ValueError("num_frames_per_block must be >= 1")

    def single_train_step(self,
                          batch: dict[str, Any],
                          iteration: int,
                          *,
                          current_vsa_sparsity: float = 0.0) -> _StepResult:
        device, dtype = self.student.device, batch["real"].dtype
        B, _S, T, C, H, W = batch["trajectory_latents"].shape

        # Gather the K relevant trajectory steps for t_list[:-1]: [B, K, T, C, H, W].
        steps = self._t_list[:-1]
        traj_indices = torch.tensor([self._t_to_traj_idx[t] for t in steps], dtype=torch.long, device=device)
        relevant = batch["trajectory_latents"].to(device, dtype=dtype)[:, traj_indices]
        indexes = self._sample_per_frame_step_idx(B, T, self._num_steps, device)
        noisy_input = torch.gather(relevant,
                                   dim=1,
                                   index=indexes[:, None, :, None, None, None].expand(B, 1, T, C, H, W)).squeeze(1)
        timestep = torch.tensor(steps, dtype=torch.float32, device=device)[indexes]  # [B, T]
        return self._kd_step(batch, noisy_input, timestep, timestep.flatten(0, 1), current_vsa_sparsity,
                             {"kd_mean_step_idx": float(indexes.float().mean().item())})

    def _sample_per_frame_step_idx(self, B: int, T: int, K: int, device: torch.device) -> torch.Tensor:
        """``[B, T]`` step indices in ``[0, K)``; each ``num_frames_per_block`` consecutive frames share one."""
        n_blocks = (T + self._num_frames_per_block - 1) // self._num_frames_per_block
        block_idx = torch.randint(0, K, (B, n_blocks), generator=self.cuda_generator, device=device)
        return block_idx.repeat_interleave(self._num_frames_per_block, dim=1)[:, :T]
