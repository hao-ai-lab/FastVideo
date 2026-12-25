# SPDX-License-Identifier: Apache-2.0
# Inspired by SGLang: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/forward_batch_info.py
import pprint
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import PIL.Image
import torch

from fastvideo.attention import AttentionMetadata

if TYPE_CHECKING:
    from torchcodec.decoders import VideoDecoder

    from fastvideo.api.schema import ContinuationState


class PipelineLoggingInfo:

    def __init__(self):
        self.stages: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def add_stage_execution_time(self, stage_name: str, execution_time: float):
        entry = self.stages.setdefault(stage_name, {})
        entry["execution_time"] = execution_time
        entry["timestamp"] = time.time()

    def add_stage_metric(self, stage_name: str, metric_name: str, value: Any):
        self.stages.setdefault(stage_name, {})[metric_name] = value

    def get_stage_info(self, stage_name: str) -> dict[str, Any]:
        return self.stages.get(stage_name, {})

    def get_execution_order(self) -> list[str]:
        return list(self.stages.keys())

    def get_total_execution_time(self) -> float:
        return sum(info.get("execution_time", 0) for info in self.stages.values())


@dataclass
class ForwardBatch:
    # TODO(will): double check that args are separate from fastvideo_args
    # properly. Also maybe think about providing an abstraction for pipeline
    # specific arguments.
    data_type: str

    generator: torch.Generator | list[torch.Generator] | None = None

    image_path: str | None = None
    image_embeds: list[torch.Tensor] = field(default_factory=list)
    pil_image: torch.Tensor | PIL.Image.Image | None = None
    last_image: torch.Tensor | PIL.Image.Image | None = None
    references: list[Any] | None = None
    preprocessed_image: torch.Tensor | None = None

    prompt: str | list[str] | None = None
    negative_prompt: str | list[str] | None = None
    prompt_path: str | None = None
    output_path: str = "outputs/"
    output_video_name: str | None = None

    video_path: str | None = None
    video_latent: torch.Tensor | None = None

    # Wan-Animate inputs: paths to the *preprocessed* driving artifacts (the
    # official wan/modules/animate/preprocess outputs), and the tensors the
    # animate stages derive from them. background/mask are replace-mode only.
    pose_video_path: str | None = None
    face_video_path: str | None = None
    background_video_path: str | None = None
    mask_video_path: str | None = None
    # None -> "animation"; normalised in AnimateConditioningLatentsStage. (The
    # batch is built from SamplingParam with Nones included, so a non-None
    # default here would never survive.)
    animate_mode: str | None = None
    pose_latents: torch.Tensor | None = None
    face_pixel_values: torch.Tensor | None = None

    # Audio-driven inputs (Wan S2V). `audio_embeds` holds the stacked wav2vec2
    # hidden states [B, num_layers, C_a, T] produced by the audio encoding stage
    # and consumed by the DiT's audio injector.
    audio_path: str | None = None
    audio_embeds: torch.Tensor | None = None

    t_thresh: float = 0.5
    num_cond_frames: int = 0

    prompt_embeds: list[torch.Tensor] = field(default_factory=list)
    negative_prompt_embeds: list[torch.Tensor] | None = None
    prompt_attention_mask: list[torch.Tensor] | None = None
    negative_attention_mask: list[torch.Tensor] | None = None
    clip_embedding_pos: list[torch.Tensor] | None = None
    clip_embedding_neg: list[torch.Tensor] | None = None

    max_sequence_length: int | None = None
    prompt_template: dict[str, Any] | None = None
    do_classifier_free_guidance: bool = False
    # When True, ``guidance_scale`` is passed into models that use embedded guidance (e.g. FLUX)
    # and must not imply classic dual-forward CFG. Use ``true_cfg_scale > 1`` for true CFG.
    use_embedded_guidance: bool = False
    true_cfg_scale: float = 1.0

    batch_size: int | None = None
    num_videos_per_prompt: int = 1
    seed: int | None = None
    seeds: list[int] | None = None
    is_prompt_processed: bool = False

    latents: torch.Tensor | None = None
    audio_latents: torch.Tensor | None = None
    lq_latents: torch.Tensor | None = None
    raw_latent_shape: tuple[int, ...] | None = None
    noise_pred: torch.Tensor | None = None
    image_latent: torch.Tensor | None = None
    # Normalized clean first frame for Wan TI2V and causal-DMD conditioning.
    first_frame_latent: torch.Tensor | None = None
    helios_latent_chunks: list[torch.Tensor] | None = None

    mouse_cond: torch.Tensor | None = None  # Shape: (B, T, 2)
    keyboard_cond: torch.Tensor | None = None  # Shape: (B, T, K)
    grid_sizes: torch.Tensor | None = None  # Shape: (3,) [F,H,W]
    num_iterations: int | None = None
    use_base_model: bool = False

    pose: str | None = None  # Camera trajectory: pose string (e.g., 'w-31') or JSON file path
    c2ws_plucker_emb: torch.Tensor | None = None  # Plucker embedding: [B, C, F_lat, H_lat, W_lat]
    action_path: str | None = None  # Directory containing poses.npy and intrinsics.npy

    trajectory_type: str | None = None
    movement_distance: float | None = None
    camera_rotation: str | None = None

    height_latents: list[int] | int | None = None
    width_latents: list[int] | int | None = None
    num_frames: list[int] | int = 1

    height: list[int] | int | None = None
    width: list[int] | int | None = None
    height_sr: list[int] | int | None = None
    width_sr: list[int] | int | None = None
    fps: list[int] | int | None = None

    timesteps: torch.Tensor | None = None
    timestep: torch.Tensor | float | int | None = None
    step_index: int | None = None
    boundary_ratio: float | None = None

    num_inference_steps: int = 50
    num_inference_steps_sr: int = 50
    guidance_scale: float = 1.0
    batch_cfg: bool = False
    guidance_scale_2: float | None = None
    guidance_rescale: float = 0.0
    eta: float = 0.0
    sigmas: list[float] | None = None

    pyramid_num_inference_steps_list: list[int] | None = None
    history_sizes: list[int] | None = None
    num_latent_frames_per_chunk: int = 9
    keep_first_frame: bool = True
    is_skip_first_chunk: bool = False
    use_zero_init: bool = True
    zero_steps: int = 1
    is_amplify_first_chunk: bool = False

    enable_teacache: bool = False

    ltx2_cfg_scale_video: float = 1.0
    ltx2_cfg_scale_audio: float = 1.0
    ltx2_modality_scale_video: float = 1.0
    ltx2_modality_scale_audio: float = 1.0
    ltx2_rescale_scale: float = 0.0
    ltx2_stg_scale_video: float = 0.0
    ltx2_stg_scale_audio: float = 0.0
    ltx2_stg_blocks_video: list[int] = field(default_factory=list)
    ltx2_stg_blocks_audio: list[int] = field(default_factory=list)
    # Enabled only by LTX-2.5 distilled presets. The refine stage supplies an
    # explicit sigma override and therefore remains deterministic.
    ltx2_use_ancestral_sampler: bool = False

    ltx2_images: list[tuple[str, int, float]] | None = None
    ltx2_image_crf: float = 33.0
    ltx2_conditioning_latent_stage1: torch.Tensor | None = None
    ltx2_conditioning_latent_stage2: torch.Tensor | None = None
    ltx2_video_conditions: list[tuple[list[str], int, float]] | None = None

    # Stable Audio (T2A): clip start/end in seconds. Parallels the
    # `SamplingParam` fields of the same name; the
    # `StableAudioConditioningStage` / `DecodingStage` read them.
    audio_start_in_s: float | None = None
    audio_end_in_s: float | None = None

    # Stable Audio A2A variation + inpainting payloads (parallel to
    # `SamplingParam`). `Any` because we accept torch tensors or numpy
    # arrays the user supplies; the latent-prep stage normalises shapes.
    init_audio: Any = None
    init_audio_strength: float | None = None
    init_noise_level: float | None = None
    inpaint_audio: Any = None
    inpaint_mask: Any = None

    n_tokens: int | None = None
    extra_step_kwargs: dict[str, Any] = field(default_factory=dict)
    modules: dict[str, Any] = field(default_factory=dict)

    output: torch.Tensor | None = None
    return_trajectory_latents: bool = False
    return_trajectory_decoded: bool = False
    trajectory_timesteps: list[torch.Tensor] | None = None
    trajectory_latents: torch.Tensor | None = None
    trajectory_decoded: list[torch.Tensor] | None = None

    continuation_state: "ContinuationState | None" = None
    return_continuation_state: bool = False

    extra: dict[str, Any] = field(default_factory=dict)

    save_video: bool = True
    return_frames: bool = False
    return_samples: bool = field(default=False, kw_only=True)

    is_cfg_negative: bool = False
    VSA_sparsity: float = 0.0
    logging_info: PipelineLoggingInfo = field(default_factory=PipelineLoggingInfo)

    def __post_init__(self):
        # LTX-2 text CFG scales; FLUX uses ``use_embedded_guidance`` so ``guidance_scale > 1`` alone
        # does not enable classifier-free guidance.
        ltx2_cfg = self.ltx2_cfg_scale_video != 1.0 or self.ltx2_cfg_scale_audio != 1.0
        if self.use_embedded_guidance:
            self.do_classifier_free_guidance = (self.true_cfg_scale > 1.0) or ltx2_cfg
        elif self.guidance_scale > 1.0 or ltx2_cfg:
            self.do_classifier_free_guidance = True
        if self.negative_prompt_embeds is None:
            self.negative_prompt_embeds = []
        if self.guidance_scale_2 is None:
            self.guidance_scale_2 = self.guidance_scale

    def __str__(self):
        return pprint.pformat(asdict(self), indent=2, width=120)


@dataclass
class TrainingBatch:
    current_timestep: int = 0
    current_vsa_sparsity: float = 0.0

    latents: torch.Tensor | None = None
    raw_latent_shape: tuple[int, ...] | None = None
    noise_latents: torch.Tensor | None = None
    encoder_hidden_states: torch.Tensor | None = None
    encoder_attention_mask: torch.Tensor | None = None

    audio_latents: torch.Tensor | None = None
    audio_noisy_model_input: torch.Tensor | None = None
    audio_timesteps: torch.Tensor | None = None
    # Audio follows an independent noise schedule, so multimodal supervised
    # fine-tuning needs its own sigma to reconstruct the clean-audio target.
    audio_sigmas: torch.Tensor | None = None
    audio_noise: torch.Tensor | None = None
    audio_encoder_hidden_states: torch.Tensor | None = None
    audio_encoder_attention_mask: torch.Tensor | None = None
    conditioning_mask: torch.Tensor | None = None

    preprocessed_image: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    image_latents: torch.Tensor | None = None
    infos: list[dict[str, Any]] | None = None
    mask_lat_size: torch.Tensor | None = None

    trajectory_latents: torch.Tensor | None = None
    trajectory_timesteps: torch.Tensor | None = None

    noisy_model_input: torch.Tensor | None = None
    timesteps: torch.Tensor | None = None
    sigmas: torch.Tensor | None = None
    noise: torch.Tensor | None = None
    training_target: torch.Tensor | None = None

    # MiniMax H3 reuses the packed row boundaries from batch preparation to
    # split the transformer's joint sequence back into video and audio outputs.
    minimax_h3_layout: Any | None = None
    attn_metadata_vsa: AttentionMetadata | None = None
    attn_metadata: AttentionMetadata | None = None

    input_kwargs: dict[str, Any] | None = None

    loss: torch.Tensor | None = None
    total_loss: float | None = None
    grad_norm: float | None = None

    encoder_hidden_states_neg: torch.Tensor | None = None
    encoder_attention_mask_neg: torch.Tensor | None = None
    conditional_dict: dict[str, Any] | None = None
    unconditional_dict: dict[str, Any] | None = None

    generator_loss: float = 0.0
    fake_score_loss: float = 0.0

    dmd_latent_vis_dict: dict[str, Any] = field(default_factory=dict)
    latent_vis_dict: dict[str, Any] = field(default_factory=dict)
    fake_score_latent_vis_dict: dict[str, Any] = field(default_factory=dict)

    # Ref2VA keeps immutable reference rows separate from DMD2's target-only
    # latent tensor. Every student/teacher/critic forward prepends these rows,
    # while losses and rollout state continue to cover only generated media.
    minimax_h3_condition_video_rows: torch.Tensor | None = None
    minimax_h3_condition_audio_rows: torch.Tensor | None = None
    # DMD2 flattens video and audio into one tensor. This immutable, batch-local
    # layout records the exact native shapes needed to split it again; keeping
    # it on the batch avoids mutable geometry state on compiled role models.
    minimax_h3_dmd_layout: Any | None = None
    # Cross-sample H3 packing retains ragged per-document latents until the
    # DMD adapter flattens them as doc.video | doc.audio | doc.video | ... .
    minimax_h3_document_video_latents: tuple[torch.Tensor, ...] | None = None
    minimax_h3_document_audio_latents: tuple[torch.Tensor, ...] | None = None
    # The text refiner and joint DiT have different document boundaries.
    minimax_h3_text_attn_metadata: AttentionMetadata | None = None

    sequence_packing_num_documents: int = 1
    sequence_packing_num_tokens: int = 0
    # Fixed transformer capacity, independent of scalar latent loss columns.
    # Zero/None retains legacy logging when token padding is disabled.
    sequence_padded_num_tokens: int = 0
    sequence_padding_ratio: float | None = None
    # Precomputed by the pack scheduler to preserve document-normalized loss
    # across variable-size packs and gradient-accumulation windows.
    sequence_packing_loss_scale: float = 1.0
    # Global effective-document fraction routed through data forcing in the
    # current packed accumulation window. None preserves legacy 0/1 metrics.
    sequence_packing_data_forced_ratio: float | None = None


@dataclass
class PreprocessBatch(ForwardBatch):
    video_loader: list["VideoDecoder"] | list[str] = field(default_factory=list)
    video_file_name: list[str] = field(default_factory=list)
