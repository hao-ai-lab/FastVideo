# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import torch

from fastvideo.attention.selector import coerce_attn_backend
from fastvideo.distributed import get_local_torch_device
from fastvideo.models.utils import pred_noise_to_pred_video
from fastvideo.platforms import AttentionBackendEnum

if TYPE_CHECKING:
    from fastvideo.pipelines import TrainingBatch
    from fastvideo.train.utils.lora import LoraConfig
    from fastvideo.train.utils.training_config import TrainingConfig

# Video models return one flow tensor. Joint video/audio models return an
# ordered pair so training methods can apply each modality's scheduler target.
NoisePrediction: TypeAlias = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _flow_to_x0(
    pred_noise: torch.Tensor,
    noisy_latents: torch.Tensor,
    timestep: torch.Tensor,
    scheduler: Any,
) -> torch.Tensor:
    return pred_noise_to_pred_video(
        pred_noise=pred_noise.flatten(0, 1),
        noise_input_latent=noisy_latents.flatten(0, 1),
        timestep=timestep,
        scheduler=scheduler,
    ).unflatten(0, pred_noise.shape[:2])


class ModelBase(ABC):
    """Per-role model instance.

    Every role (student, teacher, critic, …) gets its own ``ModelBase``
    instance, which owns its own ``transformer`` and ``noise_scheduler``.
    Heavyweight resources (VAE, dataloader, RNG seeds) are loaded lazily via
    :meth:`init_preprocessors`, which the method calls **only on the student**.
    """

    transformer: torch.nn.Module
    noise_scheduler: Any
    _trainable: bool
    _transformer_module_type = "transformer"
    # Full-weight plugins cannot retain all unsharded accumulation gradients.
    supports_gradient_accumulation_no_sync = False

    def __init__(
        self,
        *,
        trainable: bool = True,
        lora: LoraConfig | dict[str, Any] | None = None,
        attention_backend: AttentionBackendEnum | str | None = None,
    ) -> None:
        from fastvideo.train.utils.lora import LoraConfig

        self._trainable = bool(trainable)
        self._lora_config: LoraConfig | None = LoraConfig.coerce(lora)
        self._num_lora_layers = 0
        self.attention_backend = coerce_attn_backend(attention_backend)

    @property
    def attention_backend_name(self) -> str | None:
        return None if self.attention_backend is None else self.attention_backend.name

    @property
    def transformer_module_type(self) -> str:
        return str(self._transformer_module_type)

    @property
    def device(self) -> torch.device:
        return get_local_torch_device()

    @property
    def num_train_timesteps(self) -> int:
        return int(self.noise_scheduler.num_train_timesteps)

    def _enable_lora_if_configured(
        self,
        transformer: torch.nn.Module,
        *,
        prepare_for_fsdp: bool = False,
        initialization_seed: int = 0,
    ) -> bool:
        cfg = self._lora_config
        if cfg is None or not cfg.enable:
            return False
        if not self._trainable:
            raise ValueError("LoRA training requires trainable=true for the role model")

        from fastvideo.train.utils.lora import enable_lora_training

        assert cfg.rank is not None  # guaranteed by LoraConfig validation
        self._num_lora_layers = enable_lora_training(
            transformer,
            lora_rank=cfg.rank,
            lora_alpha=cfg.alpha,
            lora_target_modules=cfg.target_modules,
            prepare_for_fsdp=prepare_for_fsdp,
            initialization_seed=initialization_seed,
        )
        return True

    def init_preprocessors(self, training_config: TrainingConfig) -> None:  # noqa: B027
        """Load VAE, build dataloader, seed RNGs.

        Called only on the student by the method's ``__init__``.
        Default is a no-op so teacher/critic instances skip this.
        """

    def on_train_start(self) -> None:  # noqa: B027
        """Called once before the training loop begins."""

    def eager_optimizer_state_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        """Parameters whose optimizer state must exist before their first grad.

        Models with intermittently used trainable parameters can override this
        so strict distributed checkpoints retain a stable optimizer-state
        schema across steps.
        """
        return ()

    def decode_latents(self, latents_b_t_c_h_w: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, T, C, H, W]`` latents to ``[B, C, T, H, W]`` media.

        RL reward methods call this hook instead of reaching into
        model-specific VAE normalization details.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement decode_latents()")

    def shift_and_clamp_timestep(self, timestep: torch.Tensor) -> torch.Tensor:
        return timestep

    @abstractmethod
    def prepare_batch(
        self,
        raw_batch: dict[str, Any],
        *,
        generator: torch.Generator,
        latents_source: Literal["data", "zeros"] = "data",
    ) -> TrainingBatch:
        ...

    @abstractmethod
    def add_noise(
        self,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def add_noise_for_batch(
        self,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
    ) -> torch.Tensor:
        """Apply noise with optional immutable geometry carried by ``batch``.

        Joint packed models override this hook when splitting the tensor
        requires batch-local shape context.
        """
        return self.add_noise(clean_latents, noise, timestep)

    @abstractmethod
    def predict_noise(
        self,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "dense",
    ) -> NoisePrediction:
        """Predict video flow or an ordered ``(video, audio)`` flow pair."""

    def predict_x0(
        self,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "dense",
    ) -> torch.Tensor:
        """Convert a video-only flow prediction to clean video latents.

        This helper owns one noisy video tensor and one video scheduler. Joint
        video/audio callers apply their modality-specific conversions where
        both noisy tensors and both schedulers are available.
        """
        pred = self.predict_noise(
            noisy_latents,
            timestep,
            batch,
            conditional=conditional,
            cfg_uncond=cfg_uncond,
            attn_kind=attn_kind,
        )
        if isinstance(pred, tuple):
            raise TypeError("predict_x0 requires one video prediction tensor")
        return _flow_to_x0(pred, noisy_latents, timestep, self.noise_scheduler)

    @abstractmethod
    def backward(
        self,
        loss: torch.Tensor,
        ctx: Any,
        *,
        grad_accum_rounds: int,
    ) -> None:
        """Backward that may restore forward-context."""


class CausalModelBase(ModelBase):
    """Extension for causal / streaming model plugins.

    Cache state is internal to the model instance and keyed by *cache_tag*.
    """

    @abstractmethod
    def clear_caches(self, *, cache_tag: str = "pos") -> None:
        """Clear internal caches before starting a new rollout."""

    @abstractmethod
    def predict_noise_streaming(
        self,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool,
        cache_tag: str = "pos",
        store_kv: bool = False,
        cur_start_frame: int = 0,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "dense",
    ) -> torch.Tensor | None:
        ...

    def predict_x0_streaming(
        self,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        batch: TrainingBatch,
        *,
        conditional: bool,
        cache_tag: str = "pos",
        store_kv: bool = False,
        cur_start_frame: int = 0,
        cfg_uncond: dict[str, Any] | None = None,
        attn_kind: Literal["dense", "vsa"] = "dense",
    ) -> torch.Tensor | None:
        pred = self.predict_noise_streaming(
            noisy_latents,
            timestep,
            batch,
            conditional=conditional,
            cache_tag=cache_tag,
            store_kv=store_kv,
            cur_start_frame=cur_start_frame,
            cfg_uncond=cfg_uncond,
            attn_kind=attn_kind,
        )
        if pred is None:
            return None
        return _flow_to_x0(pred, noisy_latents, timestep, self.noise_scheduler)
