# SPDX-License-Identifier: Apache-2.0
"""Image and video encoding stages for diffusion pipelines."""

import PIL
import torch

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import ExecutionMode, FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.image_processor import ImageProcessor
from fastvideo.logger import init_logger
from fastvideo.models.vaes.common import ParallelTiledVAE
from fastvideo.models.vision_utils import (get_default_height_width, normalize, numpy_to_pt, pil_to_numpy, resize,
                                           create_default_image, preprocess_reference_image_for_clip)
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE

logger = init_logger(__name__)


def _vae_autocast(fastvideo_args: FastVideoArgs) -> tuple[torch.dtype, bool]:
    """The VAE dtype, and whether to autocast to it."""
    vae_dtype = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.vae_precision]
    return vae_dtype, (vae_dtype != torch.float32) and not fastvideo_args.disable_autocast


def _encode_with_vae(vae: ParallelTiledVAE, pixels: torch.Tensor, fastvideo_args: FastVideoArgs):
    vae_dtype, vae_autocast_enabled = _vae_autocast(fastvideo_args)
    with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=vae_autocast_enabled):
        # The decoding stage turns tiling on for the same VAE and nothing turns it back off, so decide from the config
        # here: otherwise the first generation in a process would encode untiled and every later one tiled, and the
        # same image and seed would give different conditioning.
        if fastvideo_args.pipeline_config.vae_tiling:
            vae.enable_tiling()
        if not vae_autocast_enabled:
            pixels = pixels.to(vae_dtype)
        return vae.encode(pixels)


def _matched(factor, latents: torch.Tensor):
    return factor.to(latents.device, latents.dtype) if isinstance(factor, torch.Tensor) else factor


def _shift_and_scale(latents: torch.Tensor, vae) -> torch.Tensor:
    if getattr(vae, "shift_factor", None) is not None:
        latents -= _matched(vae.shift_factor, latents)
    return latents * _matched(vae.scaling_factor, latents)


def _normalize_matrixgame_latents(latents: torch.Tensor, vae) -> torch.Tensor:
    """Apply the config's latents_mean/latents_std, else the VAE's shift_factor (with its scaling_factor, if any)."""
    if hasattr(vae.config, 'latents_mean') and hasattr(vae.config, 'latents_std'):
        latents_mean, latents_std = (torch.tensor(value, device=latents.device,
                                                  dtype=latents.dtype).view(1, -1, 1, 1, 1)
                                     for value in (vae.config.latents_mean, vae.config.latents_std))
        return (latents - latents_mean) / latents_std
    if getattr(vae, "shift_factor", None) is not None:
        latents -= _matched(vae.shift_factor, latents)
        if hasattr(vae, 'scaling_factor'):
            latents = latents * _matched(vae.scaling_factor, latents)
    return latents


def _pad_with_zero_frames(first_frame: torch.Tensor, num_frames: int) -> torch.Tensor:
    """(B, C, 1, H, W) -> (B, C, num_frames, H, W), zeros after the first frame."""
    batch_size, channels, _, height, width = first_frame.shape
    return torch.cat([first_frame, first_frame.new_zeros(batch_size, channels, num_frames - 1, height, width)], dim=2)


def _batch_sizes(batch: ForwardBatch, mode: ExecutionMode, *names: str, any_mode: bool = False) -> list[int]:
    """Read the named sizes from the batch: ints when running inference, per-sample lists when preprocessing."""
    values = [getattr(batch, name) for name in names]
    if mode == ExecutionMode.INFERENCE:
        assert all(isinstance(value, int) for value in values)
        sizes = values
    elif mode == ExecutionMode.PREPROCESS:
        assert all(isinstance(value, list) for value in values)
        sizes = [value[0] for value in values]
    elif any_mode:
        sizes = [value if isinstance(value, int) else value[0] for value in values]
    # Any other mode is unsupported and fails here with UnboundLocalError.
    return sizes


class ImageEncodingStage(PipelineStage):
    """Stage for encoding image prompts into embeddings for diffusion models."""

    def __init__(self, image_encoder, image_processor) -> None:
        super().__init__()
        self.image_processor = image_processor
        self.image_encoder = image_encoder

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        self.image_encoder = self.image_encoder.to(get_local_torch_device())
        image_inputs = self.image_processor(images=batch.pil_image, return_tensors="pt").to(get_local_torch_device())
        with set_forward_context(current_timestep=0, attn_metadata=None):
            batch.image_embeds.append(self.image_encoder(**image_inputs).last_hidden_state)

        if fastvideo_args.image_encoder_cpu_offload:
            self.image_encoder.to('cpu')

        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("pil_image", batch.pil_image, V.not_none)
        result.add_check("image_embeds", batch.image_embeds, V.is_list)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("image_embeds", batch.image_embeds, V.list_of_tensors_dims(3))
        return result


class Hy15ImageEncodingStage(ImageEncodingStage):
    """
    Stage for encoding image prompts into embeddings for HunyuanVideo1.5 models.

    Without a reference image (T2V and the super-resolution pipelines) the
    conditioning slots are zero-filled and the transformer takes its T2V branch.
    With one, SigLIP supplies ``image_embeds`` and the VAE supplies the first
    frame of the conditioning latent, which is what turns that branch off.
    """

    def __init__(self, image_encoder=None, image_processor=None, vae=None):
        super().__init__(image_encoder=image_encoder, image_processor=image_processor)
        self.vae = vae

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult()

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        """Encode the reference image once and reuse it for the whole latent batch."""
        device = get_local_torch_device()
        batch_size = batch.raw_latent_shape[0]

        if batch.pil_image is None:
            batch.image_embeds = [torch.zeros(batch_size, 729, 1152, device=device)]
            batch.video_latent = torch.zeros((batch_size, 1, *batch.raw_latent_shape[2:]), device=device)
            return batch

        if self.image_encoder is None or self.image_processor is None or self.vae is None:
            raise ValueError("HunyuanVideo 1.5 needs an image encoder, its processor and the VAE to condition on a "
                             "reference image, but this pipeline was built without them. Image-to-video requires "
                             "HunyuanVideo15ImageToVideoPipeline and an i2v checkpoint.")

        _, latent_channels, latent_temporal, latent_height, latent_width = batch.raw_latent_shape

        # The transformer reads all-zero image embeddings as "this is T2V", so
        # the SigLIP hidden states are what selects the I2V branch.
        self.image_encoder = self.image_encoder.to(device)
        encoder_dtype = next(self.image_encoder.parameters()).dtype
        image_inputs = self.image_processor.preprocess(
            images=batch.pil_image,
            do_resize=True,
            do_convert_rgb=True,
            return_tensors="pt",
        ).to(device=device, dtype=encoder_dtype)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            image_embeds = self.image_encoder(**image_inputs).last_hidden_state
        if image_embeds.shape[0] == 1:
            image_embeds = image_embeds.repeat(batch_size, 1, 1)
        elif image_embeds.shape[0] != batch_size:
            raise ValueError(f"HunyuanVideo 1.5 image embeddings have batch size {image_embeds.shape[0]}, "
                             f"but the latent batch size is {batch_size}.")
        batch.image_embeds = [image_embeds]
        if fastvideo_args.image_encoder_cpu_offload:
            self.image_encoder.to("cpu")

        # The HunyuanVideo 1.5 VAE compresses space by 16 and latent
        # preparation divides by the same ratio, so aligning the reference
        # image to 8 lets a height like 552 reach the encoder and fail
        # inside its reshape.
        image_processor = ImageProcessor(
            vae_scale_factor=fastvideo_args.pipeline_config.vae_config.arch_config.spatial_compression_ratio)
        pixels = image_processor.preprocess(batch.pil_image, batch.height, batch.width)
        pixels = pixels.unsqueeze(2).to(device=device, dtype=_vae_autocast(fastvideo_args)[0])

        self.vae = self.vae.to(device)
        cond_latents = _encode_with_vae(self.vae, pixels, fastvideo_args).mode() * self.vae.config.scaling_factor
        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")

        if cond_latents.shape[0] == 1:
            cond_latents = cond_latents.repeat(batch_size, 1, 1, 1, 1)
        elif cond_latents.shape[0] != batch_size:
            raise ValueError(f"HunyuanVideo 1.5 conditioning latents have batch size {cond_latents.shape[0]}, "
                             f"but the requested latent batch size is {batch_size}.")

        # The reference image occupies the first latent frame of the conditioning
        # stream; every later frame is zero and the mask channel marks which one is real.
        first_frame_latents = cond_latents[:, :, :1]
        cond_latents = cond_latents.new_zeros(batch_size, latent_channels, latent_temporal, latent_height, latent_width)
        cond_latents[:, :, :1] = first_frame_latents
        mask = torch.zeros_like(cond_latents[:, :1])
        mask[:, :, 0] = 1.0

        # Latents, then conditioning, then mask: the denoising stage appends
        # ``image_latent`` as one block, so the channel order has to be built
        # here. Leaving ``video_latent`` unset keeps it out of the earlier
        # branch, which would append the mask before the conditioning.
        batch.image_latent = torch.cat([cond_latents, mask], dim=1)
        assert batch.image_latent.shape[1] == latent_channels + 1
        return batch


class HYWorldImageEncodingStage(ImageEncodingStage):
    """
    Stage for encoding image prompts into embeddings and conditional latents for HYWorld models.

    ``image_latent`` spans all T latent frames, following the original HunyuanVideo-1.5 implementation: the first frame
    holds the encoded reference image, the others are zero, and a trailing mask channel is 1 for the first frame only.
    Whatever is missing (the image, an encoder) leaves zeros.
    """

    def __init__(self, image_encoder=None, image_processor=None, vae=None):
        super().__init__(image_encoder=image_encoder, image_processor=image_processor)
        self.vae = vae

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        return VerificationResult()

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        device = get_local_torch_device()
        latent_channels, latent_temporal, latent_height, latent_width = batch.raw_latent_shape[1:]
        vae_dtype, vae_autocast_enabled = _vae_autocast(fastvideo_args)
        image = batch.pil_image

        if image is None or self.image_encoder is None:
            # (384/14)^2 = 729 SigLIP tokens of hidden size 1152
            batch.image_embeds = [torch.zeros(1, 729, 1152, device=device)]
        else:
            self.image_encoder = self.image_encoder.to(device)

            # Get model dtype for proper precision matching (HY-WorldPlay uses fp16)
            model_dtype = next(self.image_encoder.parameters()).dtype

            # Resize to target resolution BEFORE SigLIP preprocessing (matching HY-WorldPlay)
            import numpy as np
            from fastvideo.models.dits.hyworld.data_utils import resize_and_center_crop
            image_np = np.array(image) if not isinstance(image, np.ndarray) else image
            image_np = resize_and_center_crop(image_np, target_width=batch.width, target_height=batch.height)

            image_inputs = self.image_processor.preprocess(images=image_np, return_tensors="pt").to(
                device=device, dtype=model_dtype)  # Match model dtype!
            with set_forward_context(current_timestep=0, attn_metadata=None):
                outputs = self.image_encoder(pixel_values=image_inputs['pixel_values'])
            batch.image_embeds = [outputs.last_hidden_state]

            if fastvideo_args.image_encoder_cpu_offload:
                self.image_encoder.to('cpu')

        if image is None or self.vae is None:
            batch.image_latent = torch.zeros(1,
                                             latent_channels + 1,
                                             latent_temporal,
                                             latent_height,
                                             latent_width,
                                             device=device)
        else:
            from torchvision import transforms
            from PIL import Image as PILImage
            import numpy as np
            if isinstance(image, np.ndarray):
                image = PILImage.fromarray(image)

            original_width, original_height = image.size
            scale_factor = max(batch.width / original_width, batch.height / original_height)
            resize_width = int(round(original_width * scale_factor))
            resize_height = int(round(original_height * scale_factor))

            ref_image_transform = transforms.Compose([
                transforms.Resize((resize_height, resize_width), interpolation=transforms.InterpolationMode.LANCZOS),
                transforms.CenterCrop((batch.height, batch.width)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            ref_images_pixel_values = ref_image_transform(image).unsqueeze(0).unsqueeze(2).to(device)

            self.vae = self.vae.to(device)
            with torch.autocast(device_type="cuda", dtype=vae_dtype, enabled=vae_autocast_enabled):
                cond_latents = self.vae.encode(ref_images_pixel_values).mode()
                cond_latents.mul_(self.vae.config.scaling_factor)

            expanded_latent = _pad_with_zero_frames(cond_latents, latent_temporal)
            mask = torch.zeros(1,
                               1,
                               latent_temporal,
                               latent_height,
                               latent_width,
                               device=device,
                               dtype=expanded_latent.dtype)
            mask[:, :, 0] = 1.0
            batch.image_latent = torch.cat([expanded_latent, mask], dim=1)

            if fastvideo_args.vae_cpu_offload:
                self.vae.to('cpu')

        batch.video_latent = torch.zeros((batch.raw_latent_shape[0], 1, *batch.raw_latent_shape[2:]), device=device)

        return batch


class MatrixGame2ImageEncodingStage(ImageEncodingStage):
    CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
    CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.pil_image is not None
        device = get_local_torch_device()
        self.image_encoder = self.image_encoder.to(device)

        image = batch.pil_image
        if isinstance(image, torch.Tensor):
            if image.dim() == 5:
                image = image[:, :, 0]  # Extract first frame: [B, C, T, H, W] -> [B, C, H, W]
        else:
            from torchvision import transforms as T
            transform = T.Compose([
                T.ToTensor(),  # [0, 1]
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # -> [-1, 1]
            ])
            image = transform(image).unsqueeze(0)  # [1, C, H, W]

        image = torch.nn.functional.interpolate(image.to(device), size=(224, 224), mode='bicubic', align_corners=False)

        # [-1, 1] to [0, 1], then CLIP normalization
        image = image * 0.5 + 0.5
        mean = torch.tensor(self.CLIP_MEAN, device=device, dtype=image.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.CLIP_STD, device=device, dtype=image.dtype).view(1, 3, 1, 1)
        image = (image - mean) / std

        with set_forward_context(current_timestep=0, attn_metadata=None):
            # WAN2_1ControlCLIPVisionConfig sets num_hidden_layers_override=31
            # so last_hidden_state is the second-to-last layer output
            batch.image_embeds.append(self.image_encoder(pixel_values=image).last_hidden_state)

        if fastvideo_args.image_encoder_cpu_offload:
            self.image_encoder.to('cpu')
        return batch


class RefImageEncodingStage(ImageEncodingStage):
    """Stage for encoding reference image prompts into embeddings for Wan2.1 Control models."""

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        device = get_local_torch_device()
        self.image_encoder = self.image_encoder.to(device)

        image = create_default_image() if batch.pil_image is None else batch.pil_image
        image_tensor = preprocess_reference_image_for_clip(image, device)
        image_inputs = self.image_processor(images=image_tensor, return_tensors="pt").to(device)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            batch.image_embeds.append(self.image_encoder(**image_inputs).last_hidden_state)

        if batch.pil_image is None:
            batch.image_embeds = [torch.zeros_like(x) for x in batch.image_embeds]

        return batch


class ImageVAEEncodingStage(PipelineStage):
    """Stage for encoding image pixel representations into latent space for image-to-video generation."""

    def __init__(self, vae: ParallelTiledVAE) -> None:
        self.vae: ParallelTiledVAE = vae

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.pil_image is not None
        preprocessing = fastvideo_args.mode == ExecutionMode.PREPROCESS
        height, width, num_frames = _batch_sizes(batch, fastvideo_args.mode, "height", "width", "num_frames")
        assert isinstance(batch.pil_image, torch.Tensor if preprocessing else PIL.Image.Image)

        self.vae = self.vae.to(get_local_torch_device())

        spatial_ratio = self.vae.spatial_compression_ratio
        image = self.preprocess(batch.pil_image, vae_scale_factor=spatial_ratio, height=height,
                                width=width).to(get_local_torch_device(), dtype=torch.float32)
        video_condition = _pad_with_zero_frames(image.unsqueeze(2), num_frames)
        encoder_output = _encode_with_vae(self.vae, video_condition, fastvideo_args)

        if preprocessing:
            latent_condition = encoder_output.mean
        else:
            if batch.generator is None:
                raise ValueError("Generator must be provided")
            latent_condition = self.retrieve_latents(encoder_output, batch.generator)

        latent_condition = _shift_and_scale(latent_condition, self.vae)

        if not preprocessing:
            # One mask channel per pixel frame of a latent frame; the image fills the first latent frame.
            temporal_ratio = self.vae.temporal_compression_ratio
            latent_height, latent_width = height // spatial_ratio, width // spatial_ratio
            mask = torch.zeros(1, 1, num_frames - 1 + temporal_ratio, latent_height, latent_width)
            mask[:, :, :temporal_ratio] = 1
            mask = mask.view(1, -1, temporal_ratio, latent_height, latent_width).transpose(1, 2)
            latent_condition = torch.concat([mask.to(latent_condition.device), latent_condition], dim=1)
        batch.image_latent = latent_condition

        if hasattr(self, 'maybe_free_model_hooks'):
            self.maybe_free_model_hooks()

        self.vae.to("cpu")

        return batch

    def retrieve_latents(self,
                         encoder_output: torch.Tensor,
                         generator: torch.Generator | None = None,
                         sample_mode: str = "sample"):
        if sample_mode == "sample":
            return encoder_output.sample(generator)
        if sample_mode == "argmax":
            return encoder_output.mode()
        raise AttributeError("Could not access latents of provided encoder_output")

    def preprocess(
            self,
            image: torch.Tensor | PIL.Image.Image,
            vae_scale_factor: int,
            height: int | None = None,
            width: int | None = None,
            resize_mode: str = "default",  # "default", "fill", "crop"
    ) -> torch.Tensor:
        if isinstance(image, PIL.Image.Image):
            height, width = get_default_height_width(image, vae_scale_factor, height, width)
            image = numpy_to_pt(pil_to_numpy(resize(image, height, width, resize_mode=resize_mode)))
        elif isinstance(image, torch.Tensor):
            # VideoTransformStage delivers uint8 [0, 255] frames via batch.pil_image
            # for the I2V preprocessing path. Convert here (not at the source) because
            # batch.pil_image is also consumed as uint8 by ImageEncodingStage (HF
            # processor does its own rescale) and by record_schema.py for parquet.
            if image.dtype == torch.uint8:
                image = image.float() / 255.0
            elif not image.dtype.is_floating_point:
                raise ValueError(f"preprocess() expected uint8 or float tensor, got {image.dtype}")
            image_min = image.min()
            image_max = image.max()
            if image_max > 1.0 + 1e-4 or image_min < -1.0 - 1e-4:
                raise ValueError("preprocess() expected tensor in [0, 1] or [-1, 1], got "
                                 f"range [{image_min.item():.3f}, {image_max.item():.3f}]")
        else:
            raise TypeError(f"preprocess() expected PIL.Image or torch.Tensor, got {type(image)}")

        # Negative values mean the image is already in [-1, 1].
        return image if image.min() < 0 else normalize(image)

    @staticmethod
    def _add_common_checks(result: VerificationResult, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> None:
        result.add_check("generator", batch.generator, V.generator_or_list_generators)
        size_check = V.list_not_empty if fastvideo_args.mode == ExecutionMode.PREPROCESS else V.positive_int
        result.add_check("height", batch.height, size_check)
        result.add_check("width", batch.width, size_check)
        result.add_check("num_frames", batch.num_frames, size_check)

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        self._add_common_checks(result, batch, fastvideo_args)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("image_latent", batch.image_latent, [V.is_tensor, V.with_dims(5)])
        return result


class VideoVAEEncodingStage(ImageVAEEncodingStage):
    """Stage for encoding video pixel representations into latent space for video-to-video generation and control."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.video_latent is not None, "Video latent input is required for VideoVAEEncodingStage"
        height, width, num_frames = _batch_sizes(batch, fastvideo_args.mode, "height", "width", "num_frames")

        self.vae = self.vae.to(get_local_torch_device())

        video_condition = self._prepare_control_video_tensor(batch.video_latent, num_frames, height, width)
        encoder_output = _encode_with_vae(self.vae, video_condition, fastvideo_args)

        generator = batch.generator
        sample_mode = "argmax" if fastvideo_args.pipeline_config.lucy_edit_task else "sample"
        if sample_mode == "sample" and generator is None:
            raise ValueError("Generator must be provided for sampled video VAE encoding")
        latent_condition = self.retrieve_latents(encoder_output, generator, sample_mode=sample_mode)

        batch.video_latent = _shift_and_scale(latent_condition, self.vae)

        if hasattr(self, 'maybe_free_model_hooks'):
            self.maybe_free_model_hooks()

        self.vae.to("cpu")

        return batch

    def _prepare_control_video_tensor(self, control_video, num_frames: int, height: int, width: int) -> torch.Tensor:
        """Truncate or zero-pad a control video to a float32 (B, C, num_frames, H, W) tensor on the local device."""
        device = get_local_torch_device()
        if isinstance(control_video, list):
            processed_frames = [
                self.preprocess(frame, vae_scale_factor=self.vae.spatial_compression_ratio, height=height,
                                width=width).to(device, dtype=torch.float32) for frame in control_video[:num_frames]
            ]
            if processed_frames:
                video_tensor = torch.cat([frame.unsqueeze(2) for frame in processed_frames], dim=2)
            else:
                video_tensor = torch.zeros(1, 3, 0, height, width, device=device, dtype=torch.float32)
        elif isinstance(control_video, torch.Tensor):
            video_tensor = control_video.to(device, dtype=torch.float32)[:, :, :num_frames]
        else:
            raise ValueError(f"Unsupported control_video type: {type(control_video)}. "
                             "Expected list of PIL Images or torch.Tensor.")

        missing_frames = num_frames - video_tensor.shape[2]
        if missing_frames > 0:
            zero_padding = video_tensor.new_zeros(*video_tensor.shape[:2], missing_frames, height, width)
            video_tensor = torch.cat([video_tensor, zero_padding], dim=2)

        return video_tensor

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("video_latent", batch.video_latent, V.not_none)
        self._add_common_checks(result, batch, fastvideo_args)
        return result

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("video_latent", batch.video_latent, [V.is_tensor, V.with_dims(5)])
        return result


class MatrixGame2ImageVAEEncodingStage(ImageVAEEncodingStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        image = batch.pil_image
        assert image is not None
        mode = fastvideo_args.mode
        height, width, num_frames = _batch_sizes(batch, mode, "height", "width", "num_frames", any_mode=True)
        if mode == ExecutionMode.INFERENCE:
            # Causal pipeline (is_causal=True) converts PIL to tensor in InputValidationStage
            assert isinstance(image, PIL.Image.Image | torch.Tensor)
        elif mode == ExecutionMode.PREPROCESS:
            assert isinstance(image, torch.Tensor)

        self.vae = self.vae.to(get_local_torch_device())

        if isinstance(image, torch.Tensor):
            if image.dim() == 5:
                first_frame = image[:, :, :1]
            elif image.dim() == 4:
                first_frame = image.unsqueeze(2)
            else:
                raise ValueError(f"Unexpected tensor dimensions: {image.dim()}")
        else:
            first_frame = self.preprocess(image,
                                          vae_scale_factor=self.vae.spatial_compression_ratio,
                                          height=height,
                                          width=width).unsqueeze(2)
        first_frame = first_frame.to(get_local_torch_device(), dtype=torch.float32)
        encoder_output = _encode_with_vae(self.vae, _pad_with_zero_frames(first_frame, num_frames), fastvideo_args)

        # Matrix-Game 2.0 uses deterministic VAE encode for the first-frame conditioning.
        # Sampling would inject random noise into the cond_concat tensor and destroy the action guidance.
        img_cond = _normalize_matrixgame_latents(encoder_output.mode(), self.vae)

        # 4 mask channels (1 on the first latent frame, 0 elsewhere), then the 16 image channels
        mask_cond = torch.ones_like(img_cond)
        mask_cond[:, :, 1:] = 0
        batch.image_latent = torch.cat([mask_cond[:, :4], img_cond], dim=1)

        if hasattr(self, 'maybe_free_model_hooks'):
            self.maybe_free_model_hooks()

        self.vae.to("cpu")

        return batch


class MatrixGame3ImageVAEEncodingStage(ImageVAEEncodingStage):

    def preprocess(
        self,
        image: torch.Tensor | PIL.Image.Image,
        vae_scale_factor: int,
        height: int | None = None,
        width: int | None = None,
        resize_mode: str = "crop",
    ) -> torch.Tensor:
        return super().preprocess(
            image,
            vae_scale_factor=vae_scale_factor,
            height=height,
            width=width,
            resize_mode=resize_mode,
        )

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        assert batch.pil_image is not None
        height, width = _batch_sizes(batch, fastvideo_args.mode, "height", "width", any_mode=True)

        self.vae = self.vae.to(get_local_torch_device())

        image = batch.pil_image
        if isinstance(image, torch.Tensor):
            if image.dim() == 5:
                image = image[:, :, :1]
            elif image.dim() == 4:
                image = image.unsqueeze(2)
            else:
                raise ValueError(f"Unexpected tensor dimensions for MatrixGame3 image: {image.shape}")
        else:
            image = self.preprocess(image,
                                    vae_scale_factor=self.vae.spatial_compression_ratio,
                                    height=height,
                                    width=width).unsqueeze(2)
        video_condition = image.to(get_local_torch_device(), dtype=torch.float32)

        encoder_output = _encode_with_vae(self.vae, video_condition, fastvideo_args)
        batch.image_latent = _normalize_matrixgame_latents(encoder_output.mode(), self.vae)

        if hasattr(self, 'maybe_free_model_hooks'):
            self.maybe_free_model_hooks()

        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")
        return batch
