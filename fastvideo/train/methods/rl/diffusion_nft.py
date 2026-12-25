# SPDX-License-Identifier: Apache-2.0
"""DiffusionNFT multi-reward policy optimization method."""

from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from fastvideo.dataset.parquet_dataset_map_style import get_parquet_files_and_length, read_row_from_parquet_file
from fastvideo.dataset.utils import collate_rows_from_parquet_schema
from fastvideo.logger import init_logger
from fastvideo.pipelines import TrainingBatch
from fastvideo.train.methods.base import LogScalar, TrainingMethod
from fastvideo.train.methods.rl.common import (
    DiffusionSampler,
    RLValidationConfig,
    SamplingConfig,
    distributed_k_repeat_indices,
    media_to_video_array,
    validation_caption,
    validation_shard_indices,
)
from fastvideo.train.methods.rl.rewards import build_multi_reward_scorer
from fastvideo.train.models.base import ModelBase
from fastvideo.train.utils.checkpoint import _FullModelState
from fastvideo.train.utils.config import get_optional_float, get_optional_int, parse_betas
from fastvideo.train.utils.optimizer import build_optimizer_and_scheduler
from fastvideo.training.training_utils import EMA_FSDP, clip_grad_norm_while_handling_failing_dtensor_cases

logger = init_logger(__name__)

_ADV_MODES = frozenset({"all", "positive_only", "negative_only", "one_only", "binary"})
_SUPPORTED_REWARDS = frozenset({"pickscore", "clipscore"})
_DECAY_PROFILES = {0: (0, 0.0, 0.0), 1: (0, 0.001, 0.5), 2: (75, 0.0075, 0.999)}


def _dist_rank_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


class _DiffusionNFTEMAState:
    """DCP state wrapper for method-owned DiffusionNFT EMA."""

    def __init__(self, method: DiffusionNFTMethod) -> None:
        self._method = method

    def state_dict(self) -> dict[str, Any]:
        ema = self._method._student_ema
        return {
            "shadow": ema.dcp_state_dict() if ema is not None else {},
            "update_count": torch.tensor(self._method._ema_update_count, dtype=torch.long),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        ema = self._method._student_ema
        shadow = state_dict.get("shadow", {})
        if ema is not None and isinstance(shadow, dict):
            ema.load_state_dict(shadow)
        cnt = state_dict.get("update_count", 0)
        self._method._ema_update_count = int(cnt.item() if torch.is_tensor(cnt) else cnt)


class DiffusionNFTMethod(TrainingMethod):
    """DiffusionNFT-style RL for diffusion models.

    This method owns the algorithm's sample-then-inner-train loop. One ``Trainer`` step corresponds to one DiffusionNFT
    outer epoch.
    """

    def __init__(self, *, cfg: Any, role_models: dict[str, ModelBase]) -> None:
        super().__init__(cfg=cfg, role_models=role_models)
        if "old" not in role_models:
            raise ValueError("DiffusionNFTMethod requires role 'old'")
        if "reference" not in role_models:
            raise ValueError("DiffusionNFTMethod requires role 'reference'")
        if not self.student._trainable:
            raise ValueError("DiffusionNFTMethod requires a trainable student")

        self.old = role_models["old"]
        self.reference = role_models["reference"]
        self.student.init_preprocessors(self.training_config)

        self._sampling_config = self._parse_sampling_config()
        self._sampler = DiffusionSampler(self._sampling_config)
        self._validation_config = RLValidationConfig.from_mapping(self.method_config.get("validation"))
        self._validation_sampling_config = self._parse_validation_sampling_config()
        self._validation_sampler = DiffusionSampler(self._validation_sampling_config)
        self._validation_items: list[tuple[int, bool, dict[str, Any]]] | None = None

        self._sample_steps = int(self._sampling_config.num_steps)
        default_bs = max(1, int(self.training_config.data.train_batch_size or 1))
        self._sample_train_batch_size = self._read_int("sample_train_batch_size", default_bs)
        self._train_batch_size = self._read_int("train_batch_size", self._sample_train_batch_size)
        self._num_batches_per_epoch = self._read_int("num_batches_per_epoch", 48)
        self._num_inner_epochs = self._read_int("num_inner_epochs", 1)
        self._num_video_per_prompt = self._read_int("num_video_per_prompt", 24)
        self._adv_clip_max = self._read_float("adv_clip_max", 5.0)
        self._timestep_fraction = self._read_float("timestep_fraction", 0.99)
        self._kl_beta = self._read_float("kl_beta", 0.0001)
        self._nft_beta = self._read_float("beta", 0.1)
        self._max_grad_norm = self._read_float("max_grad_norm", 1.0)
        self._decay_type = self._read_int("decay_type", 1)
        self._adv_mode = str(self.method_config.get("adv_mode", "all") or "all").strip().lower()
        self._terminal_progress = bool(self.method_config.get("terminal_progress", True))

        ema_cfg = self._parse_ema_config()
        self._ema_enabled = bool(ema_cfg["enabled"])
        self._ema_decay = float(ema_cfg["decay"])
        self._ema_update_after_step = int(ema_cfg["update_after_step"])
        self._validation_use_ema = bool(ema_cfg["validation"])
        self._student_ema: EMA_FSDP | None = None
        self._ema_update_count = 0
        self._trained_prompt_hashes: set[int] = set()

        if self._adv_mode not in _ADV_MODES:
            raise ValueError("method.adv_mode must be one of {all, positive_only, negative_only, one_only, binary}")

        raw_rewards = self.method_config.get("reward_fn")
        if not isinstance(raw_rewards, dict) or not raw_rewards:
            raise ValueError(
                "method.reward_fn must be a non-empty mapping, for example {pickscore: 1.0, clipscore: 1.0}")
        self._reward_fn_config = {str(k): float(v) for k, v in raw_rewards.items()}
        if bad := sorted(set(self._reward_fn_config) - _SUPPORTED_REWARDS):
            raise ValueError(
                f"Unsupported DiffusionNFT reward(s): {bad}. Only pickscore and clipscore are currently ported.")

        self._reward_scorer: Any | None = None
        self._init_optimizer_and_scheduler()

    @property
    def _optimizer_dict(self) -> dict[str, torch.optim.Optimizer]:
        return {"student": self._student_optimizer}

    @property
    def _lr_scheduler_dict(self) -> dict[str, Any]:
        return {"student": self._student_lr_scheduler}

    def manages_optimization(self) -> bool:
        return True

    def single_train_step(
        self,
        batch: dict[str, Any],
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        raise RuntimeError("DiffusionNFTMethod uses managed_train_step()")

    def managed_train_step(
        self,
        data_stream: Iterator[dict[str, Any]],
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, LogScalar]]:
        self._log_progress(
            f"[DiffusionNFT] outer step {iteration}: start sampling {self._num_batches_per_epoch} batches")
        samples = self._sample_epoch(data_stream, iteration)
        self._log_progress(f"[DiffusionNFT] outer step {iteration}: scoring rewards")
        rewards = self._score_samples(samples)
        self._log_progress(f"[DiffusionNFT] outer step {iteration}: computing advantages")
        advantages = self._compute_advantages(samples, rewards)
        self._log_progress(f"[DiffusionNFT] outer step {iteration}: start inner training")
        loss_map, metrics = self._inner_train(samples, advantages, iteration)
        self._update_old_model(iteration)
        metrics.update(self._reward_metrics(rewards))
        metrics.update(self._reward_diagnostic_metrics(samples, rewards))
        metrics["nft/num_sampled"] = float(sum(item["latents_clean"].shape[0] for item in samples))
        return loss_map, {}, metrics

    def on_validation_begin(self, iteration: int = 0) -> dict[str, LogScalar]:
        return self._maybe_run_validation(iteration)

    def get_optimizers(self, iteration: int) -> list[torch.optim.Optimizer]:
        del iteration
        return [self._student_optimizer]

    def get_lr_schedulers(self, iteration: int) -> list[Any]:
        del iteration
        return [self._student_lr_scheduler]

    def checkpoint_state(self) -> dict[str, Any]:
        states = super().checkpoint_state()
        states["roles.old.transformer"] = _FullModelState(self.old.transformer)
        if self._ema_enabled:
            states["diffusion_nft.ema"] = _DiffusionNFTEMAState(self)
        return states

    def seed_optimizer_state_for_resume(self) -> None:
        super().seed_optimizer_state_for_resume()

    def on_train_start(self) -> None:
        super().on_train_start()
        self._sync_old_from_student()
        if self._ema_enabled:
            self._student_ema = EMA_FSDP(self.student.transformer, decay=self._ema_decay, mode="local_shard")
            self._log_progress(f"[DiffusionNFT] EMA enabled (decay={self._ema_decay})")
        self._reward_scorer = build_multi_reward_scorer(self._reward_fn_config, device=self.student.device)

    def _init_optimizer_and_scheduler(self) -> None:
        oc = self.training_config.optimizer
        betas_raw = self.method_config.get("betas")
        betas = oc.betas if betas_raw is None else parse_betas(betas_raw, where="method.betas")
        params = [p for p in self.student.transformer.parameters() if p.requires_grad]
        self._student_optimizer, self._student_lr_scheduler = build_optimizer_and_scheduler(
            params=params,
            optimizer_config=oc,
            loop_config=self.training_config.loop,
            learning_rate=float(oc.learning_rate),
            betas=betas,
            scheduler_name=str(oc.lr_scheduler),
        )

    def _sample_epoch(self, data_stream: Iterator[dict[str, Any]], iteration: int) -> list[dict[str, Any]]:
        self.student.transformer.eval()
        self.old.transformer.eval()
        items: list[dict[str, Any]] = []
        n_train_ts = self._num_train_timesteps()
        with torch.no_grad():
            for idx in tqdm(
                    range(self._num_batches_per_epoch),
                    desc=f"DiffusionNFT step {iteration}: sampling",
                    position=1,
                    leave=False,
                    disable=not self._show_terminal_progress(),
            ):
                raw = self._sample_prompt_batch(data_stream, iteration, idx)
                prompts = self._extract_prompts(raw)
                batch = self.student.prepare_batch(raw, generator=self.cuda_generator, latents_source="zeros")
                res = self._sampler.sample(self.old, batch, generator=self.cuda_generator)
                clean = res.latents
                media = self.student.decode_latents(clean)
                items.append({
                    "encoder_hidden_states": batch.encoder_hidden_states.detach(),
                    "encoder_attention_mask": batch.encoder_attention_mask.detach(),
                    "latents_clean": clean.detach(),
                    "timesteps": res.timesteps[:n_train_ts].detach().unsqueeze(0).repeat(clean.shape[0], 1),
                    "media": media.detach().cpu(),
                    "prompts": prompts,
                })
        return items

    def _sample_prompt_batch(
        self,
        data_stream: Iterator[dict[str, Any]],
        iteration: int,
        batch_idx: int,
    ) -> dict[str, Any]:
        ds = getattr(getattr(self.student, "dataloader", None), "dataset", None)
        if ds is None or not all(hasattr(ds, a) for a in ("parquet_files", "lengths", "parquet_schema")):
            return self._repeat_first_prompt(next(data_stream), self._sample_train_batch_size)
        rank, world = _dist_rank_world()
        pick = distributed_k_repeat_indices(
            dataset_length=int(sum(ds.lengths)),
            batch_size=self._sample_train_batch_size,
            repeats_per_prompt=self._num_video_per_prompt,
            world_size=world,
            rank=rank,
            seed=int(self.training_config.data.seed) + (int(iteration) - 1) * self._num_batches_per_epoch + batch_idx,
        )
        rows = []
        for idx in pick.local_indices:
            row = read_row_from_parquet_file(ds.parquet_files, idx, ds.lengths)
            row["_sample_index"] = idx
            rows.append(row)
        return self._collate_rows(rows)

    def _score_samples(self, sample_items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if self._reward_scorer is None:
            raise RuntimeError("Reward scorer has not been initialized")
        media = torch.cat([it["media"] for it in sample_items], dim=0)
        prompts = [p for it in sample_items for p in it["prompts"]]
        dev = self.student.device
        return {k: v.to(device=dev, dtype=torch.float32) for k, v in self._reward_scorer(media, prompts).items()}

    @torch.no_grad()
    def _maybe_run_validation(self, iteration: int) -> dict[str, LogScalar]:
        cfg = self._validation_config
        if cfg.every_steps <= 0 or iteration % cfg.every_steps != 0:
            return {}
        if self._reward_scorer is None:
            raise RuntimeError("Reward scorer has not been initialized")
        suffix = " with EMA" if (self._validation_use_ema and self._student_ema is not None) else ""
        self._log_progress(f"[DiffusionNFT] validation step {iteration}: start {cfg.num_prompts} prompts, "
                           f"{cfg.num_steps} sampling steps{suffix}")
        with self._ema_context():
            return self._run_validation(iteration)

    @torch.no_grad()
    def _run_validation(self, iteration: int) -> dict[str, LogScalar]:
        cfg = self._validation_config
        if self._reward_scorer is None:
            raise RuntimeError("Reward scorer has not been initialized")
        self.student.transformer.eval()
        rank, _ = _dist_rank_world()
        dev = self.student.device
        prep_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 100_000 + rank)
        val_gen = torch.Generator(device=dev).manual_seed(cfg.seed + rank)

        local_rewards: dict[str, list[torch.Tensor]] = defaultdict(list)
        local_masks: list[torch.Tensor] = []
        local_logs: list[dict[str, Any]] = []
        items = self._get_validation_items()
        n_batches = max(1, (len(items) + cfg.batch_size - 1) // cfg.batch_size)

        for start in tqdm(
                range(0, len(items), cfg.batch_size),
                total=n_batches,
                desc=f"DiffusionNFT validation {iteration}",
                position=1,
                leave=False,
                disable=not self._show_terminal_progress(),
        ):
            chunk = items[start:start + cfg.batch_size]
            raw = self._collate_validation_rows([it[2] for it in chunk])
            prompts = self._extract_prompts(raw)
            batch = self.student.prepare_batch(raw, generator=prep_gen, latents_source="zeros")
            res = self._validation_sampler.sample(self.student, batch, generator=val_gen)
            media = self.student.decode_latents(res.latents).detach().cpu()

            # DiffusionNFT's original ``train_nft_sd3.py::eval_fn`` scores
            # validation samples and puts reward values in sample captions.
            rewards = self._reward_scorer(media, prompts)
            local_masks.append(torch.tensor([it[1] for it in chunk], device=dev, dtype=torch.float32))
            for k, v in rewards.items():
                local_rewards[k].append(v.to(device=dev, dtype=torch.float32))
            if cfg.log_samples:
                for i, (gidx, valid, _) in enumerate(chunk):
                    if valid:
                        local_logs.append({
                            "index": int(gidx),
                            "prompt": prompts[i],
                            "media": media[i],
                            "rewards": {
                                k: float(v[i].detach().float().cpu())
                                for k, v in rewards.items()
                            },
                        })

        if not local_rewards or not local_masks:
            return {}
        gmask = self._gather_tensor(torch.cat(local_masks, dim=0)).bool()
        metrics: dict[str, LogScalar] = {}
        for k, chunks in local_rewards.items():
            vals = self._gather_tensor(torch.cat(chunks, dim=0).detach().float())[gmask]
            if vals.numel() > 0:
                metrics[f"validation/reward/{k}"] = vals.mean()
        metrics["validation/num_prompts"] = gmask.float().sum()

        if cfg.log_samples:
            self._log_progress(f"[DiffusionNFT] validation step {iteration}: logging samples")
            self._log_validation_samples(local_logs, iteration)
        self._log_progress(f"[DiffusionNFT] validation step {iteration}: finished")
        return metrics

    def _get_validation_items(self) -> list[tuple[int, bool, dict[str, Any]]]:
        if self._validation_items is not None:
            return self._validation_items
        ds = getattr(getattr(self.student, "dataloader", None), "dataset", None)
        if ds is None:
            raise RuntimeError("DiffusionNFT validation requires the student dataloader dataset")

        data_path = self._validation_config.data_path or getattr(ds, "path",
                                                                 None) or self.training_config.data.data_path
        if self._validation_config.data_path is None or data_path == getattr(ds, "path", None):
            files, lengths = list(ds.parquet_files), list(ds.lengths)
        else:
            raw_files, raw_lens = get_parquet_files_and_length(data_path)
            files, lengths = list(raw_files), list(raw_lens)

        total = int(sum(lengths))
        if total <= 0:
            raise RuntimeError(f"Validation data_path {data_path!r} has no rows")
        rank, world = _dist_rank_world()
        items: list[tuple[int, bool, dict[str, Any]]] = []
        for idx, valid in validation_shard_indices(min(self._validation_config.num_prompts, total),
                                                   rank=rank,
                                                   world_size=world):
            row = read_row_from_parquet_file(files, idx, lengths)
            row["_sample_index"] = idx
            items.append((idx, valid, row))
        self._validation_items = items
        return items

    def _collate_validation_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return self._collate_rows(rows)

    def _collate_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        ds = getattr(getattr(self.student, "dataloader", None), "dataset", None)
        if ds is None or not hasattr(ds, "parquet_schema"):
            raise RuntimeError("DiffusionNFT requires a parquet-backed student dataset")
        return collate_rows_from_parquet_schema(
            rows,
            ds.parquet_schema,
            int(getattr(ds, "text_padding_length", 512)),
            cfg_rate=0.0,
            seed=self._validation_config.seed,
        )

    def _log_validation_samples(self, local_logs: list[dict[str, Any]], iteration: int) -> None:
        logs = self._gather_objects(local_logs)
        rank, _ = _dist_rank_world()
        tracker = getattr(self, "tracker", None)
        if rank != 0 or not logs or tracker is None:
            return
        artifacts = []
        for item in sorted(logs, key=lambda x: int(x["index"])):
            caption = validation_caption(str(item["prompt"]), item["rewards"])
            artifact = tracker.video(media_to_video_array(item["media"]), caption=caption, fps=1)
            if artifact is not None:
                artifacts.append(artifact)
        if artifacts:
            tracker.log_artifacts({"validation/videos": artifacts}, step=iteration)

    def _group_prompt_rewards(
        self,
        sample_items: list[dict[str, Any]],
        rewards: dict[str, torch.Tensor],
        *,
        record_hashes: bool = False,
    ) -> tuple[torch.Tensor, dict[str, list[int]], torch.Tensor]:
        avg = rewards["avg"].detach().float()
        g_rew = self._gather_tensor(avg)
        g_prompts = self._gather_prompts([p for it in sample_items for p in it["prompts"]])
        if len(g_prompts) != int(g_rew.shape[0]):
            raise RuntimeError("Gathered prompt count does not match gathered rewards")
        groups: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(g_prompts):
            groups[p].append(i)
            if record_hashes:
                self._trained_prompt_hashes.add(hash(p))
        return g_rew, groups, avg

    def _compute_advantages(
        self,
        sample_items: list[dict[str, Any]],
        rewards: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        g_rew, groups, avg = self._group_prompt_rewards(sample_items, rewards)
        g_adv = torch.empty_like(g_rew)
        for idxs in groups.values():
            idx_t = torch.tensor(idxs, device=g_rew.device, dtype=torch.long)
            grp = g_rew[idx_t]
            g_adv[idx_t] = (grp - grp.mean()) / (grp.std(unbiased=False) + 1e-4)

        rank, _ = _dist_rank_world()
        n_local = int(avg.shape[0])
        local_adv = g_adv[rank * n_local:(rank + 1) * n_local].to(avg.device)
        return local_adv.unsqueeze(1).repeat(1, self._num_train_timesteps())

    def _finish_optimizer_step(self) -> None:
        self._clip_student_grads()
        self._student_optimizer.step()
        self._student_lr_scheduler.step()
        self._update_ema()
        self._student_optimizer.zero_grad(set_to_none=True)

    def _inner_train(
        self,
        sample_items: list[dict[str, Any]],
        advantages: torch.Tensor,
        iteration: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, LogScalar]]:
        self.student.transformer.train()
        self.old.transformer.eval()
        self.reference.transformer.eval()
        self._student_optimizer.zero_grad(set_to_none=True)

        samples = self._collate_samples(sample_items)
        total_n = int(samples["latents_clean"].shape[0])
        n_ts = self._num_train_timesteps()
        if total_n != int(advantages.shape[0]):
            raise RuntimeError("advantages and samples have mismatched batch sizes")

        eff_accum = max(1, int(self.training_config.loop.gradient_accumulation_steps or 1)) * max(1, n_ts)
        accum = opt_steps = 0
        loss_terms: dict[str, list[torch.Tensor]] = defaultdict(list)
        n_batches = max(1, total_n // max(1, self._train_batch_size))
        bsz = max(1, total_n // n_batches)
        dev = self.student.device
        row_ids = torch.arange(total_n, device=dev)[:, None]

        with tqdm(
                total=self._num_inner_epochs * n_batches,
                desc=f"DiffusionNFT step {iteration}: training",
                position=1,
                leave=False,
                disable=not self._show_terminal_progress(),
        ) as pbar:
            for _ in range(self._num_inner_epochs):
                perm = torch.randperm(total_n, device=dev, generator=self.cuda_generator)
                shuf = {k: v[perm] for k, v in samples.items()}
                shuf_adv = advantages[perm]
                t_perms = torch.stack(
                    [torch.randperm(n_ts, device=dev, generator=self.cuda_generator) for _ in range(total_n)])
                shuf["timesteps"] = shuf["timesteps"][row_ids, t_perms]
                shuf_adv = shuf_adv[row_ids, t_perms]

                for b_idx in range(n_batches):
                    lo = b_idx * bsz
                    hi = total_n if b_idx == n_batches - 1 else lo + bsz
                    sub = {k: v[lo:hi] for k, v in shuf.items()}
                    sub_adv = shuf_adv[lo:hi]
                    for ti in range(n_ts):
                        losses, bwd_ctx = self._training_timestep_loss(sub, sub_adv[:, ti], ti)
                        self.student.backward(losses["total_loss"], bwd_ctx, grad_accum_rounds=eff_accum)
                        accum += 1
                        for k, v in losses.items():
                            loss_terms[k].append(v.detach())
                        if accum % eff_accum == 0:
                            self._finish_optimizer_step()
                            opt_steps += 1
                    pbar.update(1)

        if accum % eff_accum != 0:
            self._finish_optimizer_step()
            opt_steps += 1

        self._log_progress(f"[DiffusionNFT] outer step {iteration}: finished inner training "
                           f"({accum} micro-steps, {opt_steps} optimizer steps)")
        reduced = {
            k: self._mean_scalar_across_ranks(torch.stack(vs).mean() if vs else torch.zeros((), device=dev))
            for k, vs in loss_terms.items()
        }
        reduced.setdefault("total_loss", torch.zeros((), device=dev))
        metrics: dict[str, LogScalar] = {
            "nft/iteration": float(iteration),
            "nft/num_inner_epochs": float(self._num_inner_epochs),
            "nft/inner_micro_steps": float(accum),
            "nft/optimizer_steps": float(opt_steps),
            "ema/update_count": float(self._ema_update_count),
        }
        return reduced, metrics

    @contextlib.contextmanager
    def _ema_context(self) -> Iterator[None]:
        if self._validation_use_ema and self._student_ema is not None:
            with self._student_ema.apply_to_model(self.student.transformer):
                yield
            return
        yield

    def _update_ema(self) -> None:
        if not self._ema_enabled or self._student_ema is None:
            return
        if self._ema_update_count >= self._ema_update_after_step:
            self._student_ema.update(self.student.transformer)
        self._ema_update_count += 1

    def _log_progress(self, message: str) -> None:
        if self._terminal_progress and _dist_rank_world()[0] == 0:
            logger.info(message)

    def _show_terminal_progress(self) -> bool:
        return bool(self._terminal_progress and _dist_rank_world()[0] == 0)

    def _training_timestep_loss(
        self,
        sample: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        timestep_idx: int,
    ) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, Any]]:
        # Ported from DiffusionNFT's ``scripts/train_nft_sd3.py`` inner
        # timestep loss, adapted to WanModel's predict_noise interface.
        x0 = sample["latents_clean"]
        ts = sample["timesteps"][:, timestep_idx].to(device=x0.device)
        t_exp = (ts.float() / float(self.student.num_train_timesteps)).view(-1, *([1] * (x0.ndim - 1)))
        noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=self.cuda_generator)
        xt = ((1.0 - t_exp) * x0 + t_exp * noise).to(dtype=x0.dtype)
        batch = self._make_training_batch(sample, ts)

        with torch.no_grad():
            old_pred = self.old.predict_noise(xt, ts, batch, conditional=True, attn_kind="dense").detach()
            ref_pred = self.reference.predict_noise(xt, ts, batch, conditional=True, attn_kind="dense").detach()
        fwd_pred = self.student.predict_noise(xt, ts, batch, conditional=True, attn_kind="dense")

        adv = torch.clamp(advantages, -self._adv_clip_max, self._adv_clip_max)
        if self._adv_mode == "positive_only":
            adv = torch.clamp(adv, 0.0, self._adv_clip_max)
        elif self._adv_mode == "negative_only":
            adv = torch.clamp(adv, -self._adv_clip_max, 0.0)
        elif self._adv_mode == "one_only":
            adv = torch.where(adv > 0, torch.ones_like(adv), torch.zeros_like(adv))
        elif self._adv_mode == "binary":
            adv = torch.sign(adv)
        r = torch.clamp((adv / self._adv_clip_max) / 2.0 + 0.5, 0.0, 1.0)

        beta = self._nft_beta
        pos_pred = beta * fwd_pred + (1.0 - beta) * old_pred.detach()
        neg_pred = (1.0 + beta) * old_pred.detach() - beta * fwd_pred
        dims = tuple(range(1, x0.ndim))

        def _weighted_x0_mse(pred_v: torch.Tensor) -> torch.Tensor:
            pred_x0 = xt - t_exp * pred_v
            with torch.no_grad():
                w = torch.abs(pred_x0.double() - x0.double()).mean(dim=dims, keepdim=True).clip(min=1e-5)
            return ((pred_x0 - x0)**2 / w).mean(dim=dims)

        ori_policy = r * _weighted_x0_mse(pos_pred) / beta + (1.0 - r) * _weighted_x0_mse(neg_pred) / beta
        policy_loss = (ori_policy * self._adv_clip_max).mean()
        kl_loss = ((fwd_pred - ref_pred)**2).mean(dim=dims).mean()
        losses = {
            "total_loss": policy_loss + self._kl_beta * kl_loss,
            "policy_loss": policy_loss,
            "unweighted_policy_loss": ori_policy.mean(),
            "kl_div_loss": kl_loss,
            "old_deviate": ((fwd_pred - old_pred)**2).mean(),
            "old_kl_div": ((old_pred - ref_pred)**2).mean(),
            "x0_norm": torch.mean(x0**2),
        }
        return losses, (batch.timesteps, batch.attn_metadata)

    def _repeat_first_prompt(self, raw_batch: dict[str, Any], repeat: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in raw_batch.items():
            if torch.is_tensor(v) and v.shape[0] > 0:
                out[k] = v[:1].repeat((repeat, ) + (1, ) * (v.ndim - 1))
            elif k == "info_list" and isinstance(v, list) and v:
                out[k] = [dict(v[0]) for _ in range(repeat)]
            elif isinstance(v, list) and v:
                out[k] = [v[0] for _ in range(repeat)]
            else:
                out[k] = v
        return out

    @staticmethod
    def _extract_prompts(raw_batch: dict[str, Any]) -> list[str]:
        infos = raw_batch.get("info_list")
        if isinstance(infos, list) and infos:
            return [
                str(info.get("prompt") or info.get("caption") or "") if isinstance(info, dict) else "" for info in infos
            ]
        captions = raw_batch.get("caption_text")
        if isinstance(captions, list):
            return [str(c) for c in captions]
        raise ValueError("Could not find prompts in batch info_list or caption_text")

    def _collate_samples(self, sample_items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        keys = ("encoder_hidden_states", "encoder_attention_mask", "latents_clean", "timesteps")
        dev = self.student.device
        return {k: torch.cat([it[k] for it in sample_items], dim=0).to(dev) for k in keys}

    @staticmethod
    def _make_training_batch(sample: dict[str, torch.Tensor], timestep: torch.Tensor) -> TrainingBatch:
        batch = TrainingBatch()
        batch.encoder_hidden_states = sample["encoder_hidden_states"]
        batch.encoder_attention_mask = sample["encoder_attention_mask"]
        batch.conditional_dict = {
            "encoder_hidden_states": batch.encoder_hidden_states,
            "encoder_attention_mask": batch.encoder_attention_mask,
        }
        batch.timesteps = timestep
        batch.raw_latent_shape = tuple(sample["latents_clean"].shape)
        return batch

    def _num_train_timesteps(self) -> int:
        if self._sampling_config.timesteps is not None:
            sched_len = len(self._sampling_config.timesteps)
        elif self._sampling_config.sigmas is not None:
            sched_len = len(self._sampling_config.sigmas)
        else:
            sched_len = self._sample_steps
        return max(1, min(sched_len, int(sched_len * self._timestep_fraction)))

    def _clip_student_grads(self) -> None:
        if self._max_grad_norm <= 0.0:
            return
        params = list(self.student.transformer.parameters())
        clip_grad_norm_while_handling_failing_dtensor_cases(params, self._max_grad_norm, foreach=None)

    @torch.no_grad()
    def _sync_old_from_student(self) -> None:
        for src, tgt in zip(self.student.transformer.parameters(), self.old.transformer.parameters(), strict=True):
            tgt.data.copy_(src.data)

    @torch.no_grad()
    def _update_old_model(self, iteration: int) -> None:
        decay = self._return_decay(iteration, self._decay_type)
        for src, tgt in zip(self.student.transformer.parameters(), self.old.transformer.parameters(), strict=True):
            tgt.data.copy_(tgt.data * decay + src.data * (1.0 - decay))

    @staticmethod
    def _return_decay(step: int, decay_type: int) -> float:
        # Ported from DiffusionNFT's ``scripts/train_nft_sd3.py::return_decay``.
        if decay_type not in _DECAY_PROFILES:
            raise ValueError(f"Unsupported decay_type: {decay_type}")
        flat, uprate, uphold = _DECAY_PROFILES[decay_type]
        return 0.0 if step < flat else min((step - flat) * uprate, uphold)

    def _reward_metrics(self, rewards: dict[str, torch.Tensor]) -> dict[str, LogScalar]:
        return {f"reward/{k}": self._gather_tensor(v.detach().float()).mean() for k, v in rewards.items()}

    def _reward_diagnostic_metrics(
        self,
        sample_items: list[dict[str, Any]],
        rewards: dict[str, torch.Tensor],
    ) -> dict[str, LogScalar]:
        g_rew, groups, _ = self._group_prompt_rewards(sample_items, rewards, record_hashes=True)
        if not groups:
            return {}

        grouped = [g_rew[torch.tensor(idxs, device=g_rew.device, dtype=torch.long)].float() for idxs in groups.values()]
        std_t = torch.stack([g.std(unbiased=False) for g in grouped])
        metrics: dict[str, LogScalar] = {
            "group_size": sum(float(g.numel()) for g in grouped) / max(1, len(grouped)),
            "trained_prompt_num": float(len(self._trained_prompt_hashes)),
            "zero_std_ratio": (std_t == 0).float().mean(),
            "reward_std_mean": std_t.mean(),
        }
        for pct in (100, 75, 50, 25, 10):
            metrics[f"mean_reward_{pct}"] = self._mean_of_top_group_rewards(grouped, pct)
        return metrics

    @staticmethod
    def _mean_of_top_group_rewards(grouped_rewards: list[torch.Tensor], top_percentage: int) -> torch.Tensor:
        means = []
        for rew in grouped_rewards:
            if rew.numel() == 0:
                continue
            if top_percentage == 100:
                means.append(rew.mean())
                continue
            thr = torch.quantile(rew.float(), (100 - float(top_percentage)) / 100.0)
            top = rew[rew >= thr]
            if top.numel() > 0:
                means.append(top.mean())
        if not means:
            return torch.zeros((), device=grouped_rewards[0].device if grouped_rewards else torch.device("cpu"))
        return torch.stack(means).mean()

    @staticmethod
    def _gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return tensor.detach()
        bufs = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(bufs, tensor.contiguous())
        return torch.cat(bufs, dim=0).detach()

    @staticmethod
    def _mean_scalar_across_ranks(value: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return value.detach()
        out = value.detach().clone()
        dist.all_reduce(out, op=dist.ReduceOp.AVG)
        return out

    @staticmethod
    def _gather_objects(items: list[Any]) -> list[Any]:
        if not (dist.is_available() and dist.is_initialized()):
            return list(items)
        gathered: list[list[Any] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, list(items))
        return [x for rank_items in gathered if rank_items is not None for x in rank_items]

    @classmethod
    def _gather_prompts(cls, prompts: list[str]) -> list[str]:
        return cls._gather_objects(prompts)

    def _read_int(self, key: str, default: int) -> int:
        val = get_optional_int(self.method_config, key, where=f"method.{key}")
        return int(default if val is None else val)

    def _read_float(self, key: str, default: float) -> float:
        val = get_optional_float(self.method_config, key, where=f"method.{key}")
        return float(default if val is None else val)

    def _inherit_flow_shift(self, raw: dict[str, Any]) -> None:
        if raw.get("flow_shift") in (None, "inherit"):
            shift = getattr(getattr(self.training_config, "pipeline_config", None), "flow_shift", None)
            if shift is not None:
                raw["flow_shift"] = float(shift)

    def _parse_sampling_config(self) -> SamplingConfig:
        raw = self.method_config.get("sampling")
        if isinstance(raw, dict):
            raw = dict(raw)
            self._inherit_flow_shift(raw)
        return SamplingConfig.from_mapping(raw)

    def _parse_validation_sampling_config(self) -> SamplingConfig:
        raw = dict(self.method_config.get("sampling", {}) or {})
        val_samp = self._validation_config.sampling
        if val_samp is not None:
            raw.update(val_samp)
        if val_samp is None or "num_steps" not in val_samp:
            raw["num_steps"] = self._validation_config.num_steps
        self._inherit_flow_shift(raw)
        return SamplingConfig.from_mapping(raw)

    def _parse_ema_config(self) -> dict[str, bool | float | int]:
        raw = self.method_config.get("ema")
        cfg: dict[str, bool | float | int] = {"enabled": True, "decay": 0.9, "update_after_step": 0, "validation": True}
        if raw is None:
            return cfg
        if isinstance(raw, bool | str | int):
            cfg["enabled"] = self._coerce_bool(raw, where="method.ema")
            return cfg
        if not isinstance(raw, dict):
            raise ValueError("method.ema must be a bool or mapping")
        if extra := sorted(set(raw) - set(cfg)):
            raise ValueError(f"Unsupported method.ema key(s): {extra}")
        if "enabled" in raw:
            cfg["enabled"] = self._coerce_bool(raw["enabled"], where="method.ema.enabled")
        if "decay" in raw:
            decay = float(raw["decay"])
            if not 0.0 <= decay <= 1.0:
                raise ValueError("method.ema.decay must be in [0, 1]")
            cfg["decay"] = decay
        if "update_after_step" in raw:
            step = int(raw["update_after_step"])
            if step < 0:
                raise ValueError("method.ema.update_after_step must be >= 0")
            cfg["update_after_step"] = step
        if "validation" in raw:
            cfg["validation"] = self._coerce_bool(raw["validation"], where="method.ema.validation")
        return cfg

    @staticmethod
    def _coerce_bool(value: Any, *, where: str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return bool(value)
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"1", "true", "yes", "on"}:
                return True
            if low in {"0", "false", "no", "off"}:
                return False
        raise ValueError(f"{where} must be a boolean")
