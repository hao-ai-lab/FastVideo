# SPDX-License-Identifier: Apache-2.0
"""Wan pipeline and component defaults; sampling presets stay pipeline-local."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from fastvideo.configs.models import DiTConfig, EncoderConfig, VAEConfig
from fastvideo.configs.models.dits.wan_animate import WanAnimateConfig as WanAnimateDiTConfig
from fastvideo.configs.models.dits.wan_s2v import WanS2VConfig as WanS2VDiTConfig
from fastvideo.models.wan.config import WanVideoArchConfig, WanVideoConfig
from fastvideo.configs.models.encoders import (BaseEncoderOutput, CLIPVisionConfig, T5Config,
                                               WAN2_1ControlCLIPVisionConfig)
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.models.wan.vae_config import WanVAEArchConfig, WanVAEConfig
from fastvideo.platforms import AttentionBackendEnum


def t5_postprocess_text(outputs: BaseEncoderOutput) -> torch.Tensor:
    mask: torch.Tensor = outputs.attention_mask
    hidden_state: torch.Tensor = outputs.last_hidden_state
    seq_lens = mask.gt(0).sum(dim=1).long()
    assert torch.isnan(hidden_state).sum() == 0
    prompt_embeds = [u[:v] for u, v in zip(hidden_state, seq_lens, strict=True)]
    prompt_embeds_tensor: torch.Tensor = torch.stack(
        [torch.cat([u, u.new_zeros(512 - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0)
    return prompt_embeds_tensor


@dataclass
class WanT2V480PConfig(PipelineConfig):
    """Base configuration for Wan T2V 1.3B pipeline architecture."""

    # WanConfig-specific parameters with defaults
    # DiT
    dit_config: DiTConfig = field(default_factory=WanVideoConfig)
    # VAE
    vae_config: VAEConfig = field(default_factory=WanVAEConfig)
    vae_tiling: bool = False
    vae_sp: bool = False

    # Denoising stage
    flow_shift: float | None = 3.0

    # Text encoding stage
    text_encoder_configs: tuple[EncoderConfig, ...] = field(default_factory=lambda: (T5Config(), ))
    postprocess_text_funcs: tuple[Callable[[BaseEncoderOutput], torch.Tensor],
                                  ...] = field(default_factory=lambda: (t5_postprocess_text, ))

    # Precision for each component
    precision: str = "bf16"
    # Keep the VAE *encode* in fp32: for I2V/causal Wan variants the image/video
    # VAE encode seeds the denoising trajectory, and bf16 there shifts the output
    # (e.g. Matrix-Game-2.0 SSIM 0.98 -> 0.76). Decode is output-only, so we lower
    # just the decode below.
    vae_precision: str = "fp32"
    # bf16 VAE *decode* is effectively lossless (MS-SSIM 0.9999 vs fp32 on an
    # identical latent) and faster; the same AutoencoderKLWan already runs bf16
    # in Cosmos-Predict2.5 and fp16 in Cosmos. Inherited by all Wan variants
    # (incl. I2V/causal) — decode-only, so encode trajectories are untouched.
    vae_decode_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("fp32", ))

    # self-forcing params
    warp_denoising_step: bool = True

    # WanConfig-specific added parameters

    def __post_init__(self):
        self.vae_config.load_encoder = False
        self.vae_config.load_decoder = True


@dataclass
class WanT2V720PConfig(WanT2V480PConfig):
    """Base configuration for Wan T2V 14B 720P pipeline architecture."""

    # WanConfig-specific parameters with defaults

    # Denoising stage
    flow_shift: float | None = 5.0


@dataclass
class WanI2V480PConfig(WanT2V480PConfig):
    """Base configuration for Wan I2V 14B 480P pipeline architecture."""

    # WanConfig-specific parameters with defaults

    # Precision for each component
    image_encoder_config: EncoderConfig = field(default_factory=CLIPVisionConfig)
    image_encoder_precision: str = "fp32"

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


@dataclass
class WanI2V720PConfig(WanI2V480PConfig):
    """Base configuration for Wan I2V 14B 720P pipeline architecture."""

    # WanConfig-specific parameters with defaults

    # Denoising stage
    flow_shift: float | None = 5.0


@dataclass
class WANV2VConfig(WanI2V480PConfig):
    """Configuration for WAN2.1 1.3B Control pipeline."""

    image_encoder_config: EncoderConfig = field(default_factory=WAN2_1ControlCLIPVisionConfig)
    # CLIP encoder precision
    image_encoder_precision: str = 'bf16'


@dataclass
class FastWan2_1_T2V_480P_Config(WanT2V480PConfig):
    """Base configuration for FastWan T2V 1.3B 480P pipeline architecture with DMD"""

    # WanConfig-specific parameters with defaults

    # Denoising stage
    flow_shift: float | None = 8.0
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 757, 522])


@dataclass
class Wan2_2_TI2V_5B_Config(WanT2V480PConfig):
    flow_shift: float | None = 5.0
    ti2v_task: bool = True
    expand_timesteps: bool = True

    def __post_init__(self) -> None:
        assert not (self.ti2v_task and self.lucy_edit_task)
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
        self.dit_config.expand_timesteps = self.expand_timesteps


@dataclass
class LucyEditDevConfig(Wan2_2_TI2V_5B_Config):
    """Configuration for Decart Lucy Edit Dev video editing."""

    dit_config: DiTConfig = field(default_factory=lambda: WanVideoConfig(arch_config=WanVideoArchConfig(
        num_attention_heads=24,
        in_channels=96,
        out_channels=48,
        ffn_dim=14336,
        num_layers=30,
    )))
    vae_config: VAEConfig = field(default_factory=lambda: WanVAEConfig(arch_config=WanVAEArchConfig(
        base_dim=160,
        decoder_base_dim=256,
        z_dim=48,
        in_channels=12,
        out_channels=12,
        scale_factor_spatial=16,
        patch_size=2,
        is_residual=True,
        clip_output=False,
        latents_mean=(
            -0.2289,
            -0.0052,
            -0.1323,
            -0.2339,
            -0.2799,
            0.0174,
            0.1838,
            0.1557,
            -0.1382,
            0.0542,
            0.2813,
            0.0891,
            0.1570,
            -0.0098,
            0.0375,
            -0.1825,
            -0.2246,
            -0.1207,
            -0.0698,
            0.5109,
            0.2665,
            -0.2108,
            -0.2158,
            0.2502,
            -0.2055,
            -0.0322,
            0.1109,
            0.1567,
            -0.0729,
            0.0899,
            -0.2799,
            -0.1230,
            -0.0313,
            -0.1649,
            0.0117,
            0.0723,
            -0.2839,
            -0.2083,
            -0.0520,
            0.3748,
            0.0152,
            0.1957,
            0.1433,
            -0.2944,
            0.3573,
            -0.0548,
            -0.1681,
            -0.0667,
        ),
        latents_std=(
            0.4765,
            1.0364,
            0.4514,
            1.1677,
            0.5313,
            0.4990,
            0.4818,
            0.5013,
            0.8158,
            1.0344,
            0.5894,
            1.0901,
            0.6885,
            0.6165,
            0.8454,
            0.4978,
            0.5759,
            0.3523,
            0.7135,
            0.6804,
            0.5833,
            1.4146,
            0.8986,
            0.5659,
            0.7069,
            0.5338,
            0.4889,
            0.4917,
            0.4069,
            0.4999,
            0.6866,
            0.4093,
            0.5709,
            0.6065,
            0.6415,
            0.4944,
            0.5726,
            1.2042,
            0.5458,
            1.6887,
            0.3971,
            1.0600,
            0.3943,
            0.5537,
            0.5444,
            0.4089,
            0.7468,
            0.7744,
        ),
    )))
    ti2v_task: bool = False
    lucy_edit_task: bool = True

    def __post_init__(self) -> None:
        assert not (self.ti2v_task and self.lucy_edit_task)
        # Lucy uses Wan2.2's enhanced 48-channel VAE latents. Denoising
        # concatenates noise + video latents, matching the 96-channel
        # transformer input declared above.
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
        self.dit_config.expand_timesteps = self.expand_timesteps


@dataclass
class FastWan2_2_TI2V_5B_Config(Wan2_2_TI2V_5B_Config):
    flow_shift: float | None = 5.0
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 757, 522])


@dataclass
class FastWan2_2_TI2V_5B_FullAttn_Config(FastWan2_2_TI2V_5B_Config):
    """Dense T2V configuration for the FullAttn checkpoint and legacy alias."""

    ti2v_task: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.ti2v_task = False
        self.vae_config.load_encoder = False
        self.dit_config.arch_config._supported_attention_backends = (AttentionBackendEnum.FLASH_ATTN,
                                                                     AttentionBackendEnum.TORCH_SDPA,
                                                                     AttentionBackendEnum.SAGE_ATTN,
                                                                     AttentionBackendEnum.SAGE_ATTN_THREE,
                                                                     AttentionBackendEnum.ATTN_QAT_INFER,
                                                                     AttentionBackendEnum.FLASHINFER)

    def validate_runtime_request(self, workload: str, attention_backend: AttentionBackendEnum | str | None) -> None:
        """Reject unsupported requests before the dense checkpoint is loaded.

        The separate FullAttn-to-VSA LoRA recipe selects a VSA-capable training
        config; it does not relax this inference-only guard.
        """
        from fastvideo.attention.selector import coerce_attn_backend

        if workload != "t2v":
            raise ValueError(f"FastWan2.2-TI2V-5B-FullAttn does not support workload type {workload!r}; "
                             "supported workload: 't2v'.")
        # Overrides such as FastVideoArgs.from_kwargs(ti2v_task=True) are
        # applied after __post_init__, so re-check the resulting value here.
        # WanDMDPipeline never prepares the first-frame latent TI2V needs.
        if self.ti2v_task:
            raise ValueError("FastWan2.2-TI2V-5B-FullAttn does not support ti2v_task=True; "
                             "it is a T2V-only checkpoint without first-frame conditioning.")
        if coerce_attn_backend(attention_backend) is AttentionBackendEnum.VIDEO_SPARSE_ATTN:
            raise ValueError("FastWan2.2-TI2V-5B-FullAttn is incompatible with VIDEO_SPARSE_ATTN; "
                             "use a dense backend such as TORCH_SDPA or FLASH_ATTN, or automatic selection.")

    def validate_request_inputs(self, batch: Any) -> None:
        """Reject image conditioning instead of silently generating text-only video."""
        if batch.image_path is not None or batch.pil_image is not None:
            raise ValueError("FastWan2.2-TI2V-5B-FullAttn is T2V-only and does not accept an input image; "
                             "remove image_path from the request.")


@dataclass
class Wan2_2_T2V_A14B_Config(WanT2V480PConfig):
    flow_shift: float | None = 12.0
    boundary_ratio: float | None = 0.875

    # self-forcing params
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 750, 500, 250])
    warp_denoising_step: bool = True

    def __post_init__(self) -> None:
        self.dit_config.boundary_ratio = self.boundary_ratio


@dataclass
class Wan2_2_I2V_A14B_Config(WanI2V480PConfig):
    flow_shift: float | None = 5.0
    boundary_ratio: float | None = 0.900

    def __post_init__(self) -> None:
        super().__post_init__()
        self.dit_config.boundary_ratio = self.boundary_ratio


# =============================================
# ============= Causal Self-Forcing =============
# =============================================
@dataclass
class SelfForcingWanT2V480PConfig(WanT2V480PConfig):
    is_causal: bool = True
    flow_shift: float | None = 5.0
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 750, 500, 250])
    warp_denoising_step: bool = True


@dataclass
class SelfForcingWan2_2_T2V480PConfig(Wan2_2_T2V_A14B_Config):
    is_causal: bool = True
    flow_shift: float | None = 12.0
    boundary_ratio: float | None = 0.875
    dmd_denoising_steps: list[int] | None = field(default_factory=lambda: [1000, 850, 700, 550, 350, 275, 200, 125])
    warp_denoising_step: bool = True

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True


# =============================================
# ========== Wan2.2 Animate (14B) =============
# =============================================
@dataclass
class WanAnimate14BConfig(WanI2V720PConfig):
    """Configuration for Wan2.2-Animate-14B character animation / replacement.

    Despite the Wan2.2 branding this is a *dense* 14B DiT on the Wan2.1-I2V
    skeleton (single expert, Wan2.1 16-channel VAE, CLIP image branch), so it
    subclasses the I2V config -- not the A14B MoE one. The inherited pieces
    are all correct as-is: CLIPVisionConfig matches the checkpoint's ViT-H
    image encoder (image_dim 1280), the I2V ``__post_init__`` loads the VAE
    encoder (needed for the reference image, the pose video and the previous
    segment's guidance frames), and flow_shift 5.0 matches the official
    runner (``wan_animate_14B.py``: sample_shift 5.0, 20 steps, CFG 1.0 --
    steps and guidance land in the preset, not here).
    """

    dit_config: DiTConfig = field(default_factory=WanAnimateDiTConfig)


# =============================================
# ============= Wan2.2 S2V (speech-to-video) ==
# =============================================
@dataclass
class WanS2V14BConfig(WanT2V480PConfig):
    """Configuration for Wan2.2-S2V-14B audio-driven video generation.

    S2V keeps the Wan2.1 16-channel VAE (the checkpoint ships ``Wan2.1_VAE.pth``),
    unlike the Wan2.2 TI2V line which moved to the 48-channel VAE. The encoder is
    needed to embed the reference image and motion frames, not just to decode.
    """

    dit_config: DiTConfig = field(default_factory=WanS2VDiTConfig)
    flow_shift: float | None = 5.0
    # wav2vec2 stays fp32: its 25 hidden states are mixed down by a learned
    # weighting whose output drives lip-sync, and the encoder is cheap.
    audio_encoder_precision: str = "fp32"
    # (raw frames, latent frames) of motion context carried between clips.
    # The official runner uses 73 raw / 19 latent (wan_s2v_14B.py:
    # transformer.motion_frames = 73); the (17, 5) in the model's function
    # signature is a stale default. The first number pads the audio before
    # downsampling, the second trims it after, re-aligning audio with video.
    motion_frames: tuple[int, int] = (73, 19)
    # Frames the transformer generates per clip (the official runner's
    # ``infer_frames``; must be 4n). The first clip loses 3 warm-up frames on
    # decode, so 84 makes a single clip show exactly the 81-frame default that
    # FastVideo's 4k+1 frame contract expects. Longer requests chain clips.
    clip_frames: int = 84

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True
