# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import PIL.Image
import torch
import torchvision.transforms.functional as TF
from torch.distributed.tensor import DTensor

from fastvideo.distributed import get_local_torch_device
from fastvideo.fastvideo_args import FastVideoArgs
from fastvideo.forward_context import set_forward_context
from fastvideo.models.vision_utils import load_image
from fastvideo.pipelines.basic.pan2.negative_prompt import render_pan2_default_negative_prompt
from fastvideo.pipelines.pipeline_batch_info import ForwardBatch
from fastvideo.pipelines.stages.base import PipelineStage
from fastvideo.pipelines.stages.denoising import DenoisingStage
from fastvideo.pipelines.stages.input_validation import InputValidationStage
from fastvideo.pipelines.stages.text_encoding import TextEncodingStage
from fastvideo.pipelines.stages.timestep_preparation import TimestepPreparationStage
from fastvideo.pipelines.stages.validators import StageValidators as V
from fastvideo.pipelines.stages.validators import VerificationResult
from fastvideo.utils import PRECISION_TO_TYPE

_USER_HEADER = "<|im_start|>user\n"


def _set_default_negative_prompt(batch: ForwardBatch) -> None:
    if not getattr(batch, "do_classifier_free_guidance", False):
        return
    if getattr(batch, "negative_prompt", None):
        return
    nf = batch.num_frames[0] if isinstance(batch.num_frames, list) else batch.num_frames
    fps = batch.fps[0] if isinstance(batch.fps, list) else batch.fps
    batch.negative_prompt = render_pan2_default_negative_prompt(nf, fps or 24)


class PAN2InputValidationStage(InputValidationStage):

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _set_default_negative_prompt(batch)
        orig_path = batch.image_path
        # Loaded as the reference sampler does: the stored pixels, without the
        # rotation of an EXIF orientation tag.
        if orig_path is not None and not orig_path.endswith(".mp4"):
            batch.pil_image = load_image(orig_path, exif_transpose=False)
            batch.image_path = None
        try:
            batch = super().forward(batch, fastvideo_args)
        finally:
            batch.image_path = orig_path

        pcfg = fastvideo_args.pipeline_config
        vae_arch = pcfg.vae_config.arch_config
        spatial_step = vae_arch.spatial_compression_ratio * pcfg.dit_config.arch_config.patch_size[1]
        if batch.height % spatial_step != 0 or batch.width % spatial_step != 0:
            raise ValueError(
                f"PAN2 height and width must be divisible by {spatial_step}, got {batch.height} and {batch.width}.")
        t_step = vae_arch.temporal_compression_ratio
        if (batch.num_frames - 1) % t_step != 0:
            raise ValueError(f"PAN2 num_frames - 1 must be divisible by {t_step}, got {batch.num_frames}.")
        if batch.pil_image is not None and not isinstance(batch.pil_image, PIL.Image.Image):
            raise ValueError("PAN2 image-to-video expects the first frame as a PIL image or an image_path.")
        return batch


class PAN2TextEncodingStage(TextEncodingStage):
    """Encodes a prompt with PAN2's chat template.

    PAN2 conditions on the tokens after the ``<|im_start|>user\\n`` header (the prompt and the assistant header),
    read from the text encoder's hidden states with its last ``text_encoder_skip_layers`` layers skipped.

    An empty or missing negative prompt is replaced by the release's default one, its time ranges set to the clip's
    duration, as in the reference sampler. A single space encodes the empty unconditional prompt PAN2 trained with.
    """

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        _set_default_negative_prompt(batch)
        return super().forward(batch, fastvideo_args)

    @staticmethod
    def tokenize(tokenizer: Any, prompt: str, system_prompt: str, max_length: int) -> tuple[torch.Tensor, int]:
        """Token ids truncated to ``max_length`` tokens after the user header, and where that header ends."""
        # An empty prompt is encoded as a single space, as in training.
        convo = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt or " "
            },
        ]
        tok_ids = tokenizer.apply_chat_template(convo, add_generation_prompt=True, tokenize=True,
                                                return_dict=True)["input_ids"]
        if isinstance(tok_ids, torch.Tensor):
            tok_ids = tok_ids.tolist()
        if tok_ids and isinstance(tok_ids[0], list):
            tok_ids = tok_ids[0]

        prefix_ids = tokenizer(_USER_HEADER, add_special_tokens=False)["input_ids"]
        plen = len(prefix_ids)
        start = next((i + plen for i in range(len(tok_ids)) if tok_ids[i:i + plen] == prefix_ids), None)
        if start is None:
            raise ValueError(f"The PAN2 tokenizer's chat template has no {_USER_HEADER!r} header.")
        return torch.tensor([tok_ids[:start + max_length]], dtype=torch.long), start

    @torch.no_grad()
    def encode_text(
        self,
        text: str | list[str],
        fastvideo_args: FastVideoArgs,
        encoder_index: int | list[int] | None = None,
        return_attention_mask: bool = False,
        return_type: str = "list",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_length: int | Sequence[int | None] | None = None,
        truncation: bool | None = None,
        padding: bool | str | None = None,
    ):
        del encoder_index, truncation, padding
        pcfg = fastvideo_args.pipeline_config
        prompts = [text] if isinstance(text, str) else list(text)
        if len(prompts) != 1:
            raise ValueError(f"PAN2 encodes one prompt per request, got {len(prompts)}.")
        limit = max_length[0] if isinstance(max_length, Sequence) else max_length
        limit = limit or pcfg.text_max_sequence_length

        tokenizer = self.tokenizers[0]
        encoder = self.text_encoders[0]
        target_dev = torch.device(device) if device is not None else get_local_torch_device()

        # A module parked on CPU by text_encoder_cpu_offload computes on the target device and goes back afterwards;
        # FSDP-wrapped (DTensor) encoders move their own shards.
        sample_param = next(encoder.parameters(), None)
        run_dev = sample_param.device if sample_param is not None else target_dev
        relocated = False
        if sample_param is not None and not isinstance(sample_param, DTensor) and run_dev.type != target_dev.type:
            encoder = encoder.to(target_dev)
            run_dev = target_dev
            relocated = True

        token_ids, crop_idx = self.tokenize(tokenizer, prompts[0], pcfg.text_system_prompt, limit)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            out = encoder(input_ids=token_ids.to(run_dev), output_hidden_states=True)
        layer_idx = -(pcfg.text_encoder_skip_layers + 1)
        # fp32 is exact for the bf16 encoder output; the denoiser casts the embeddings to the DiT dtype.
        embeds = out.hidden_states[layer_idx][:, crop_idx:].to(device=target_dev,
                                                               dtype=dtype or torch.float32,
                                                               copy=True)
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=target_dev)
        if relocated and fastvideo_args.text_encoder_cpu_offload:
            encoder.to("cpu")
        return self.return_embeds([embeds], [mask], return_type, return_attention_mask, [0])


class PAN2TimestepPreparationStage(TimestepPreparationStage):
    """PAN2 samples on uniformly spaced sigmas from 1 down to (excluding) 0; the scheduler applies the shift."""

    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        if batch.timesteps is None and batch.sigmas is None:
            batch.sigmas = np.linspace(1.0, 0.0, batch.num_inference_steps + 1)[:-1].tolist()
        return super().forward(batch, fastvideo_args)


class PAN2ConditioningStage(PipelineStage):
    """Builds the conditioning latents and mask that PAN2 stacks after the noisy latents along channels.

    Text-to-video conditions on zeros. Image-to-video fills the first latent frame with the normalized VAE latents
    of the first frame, scaled to cover the output and center cropped, and sets that frame's mask channel to one.
    """

    def __init__(self, vae) -> None:
        super().__init__()
        self.vae = vae

    @staticmethod
    def preprocess_image(image: PIL.Image.Image, height: int, width: int) -> torch.Tensor:
        # Scale to cover target canvas, center-crop, normalize to [-1, 1], return [1, 3, 1, H, W].
        rgb = image.convert("RGB")
        ratio = max(width / rgb.width, height / rgb.height)
        resized = rgb.resize((round(rgb.width * ratio), round(rgb.height * ratio)), resample=PIL.Image.LANCZOS)
        x0 = round((resized.width - width) / 2)
        y0 = round((resized.height - height) / 2)
        cropped = resized.crop((x0, y0, x0 + width, y0 + height))
        return (TF.to_tensor(cropped) * 2.0 - 1.0).unsqueeze(0).unsqueeze(2)

    def _encode_first_frame(self, image: PIL.Image.Image, batch: ForwardBatch,
                            fastvideo_args: FastVideoArgs) -> torch.Tensor:
        dev = get_local_torch_device()
        vae_dt = PRECISION_TO_TYPE[fastvideo_args.pipeline_config.vae_precision]
        self.vae = self.vae.to(dev)
        pix = self.preprocess_image(image, batch.height, batch.width).to(device=dev, dtype=vae_dt)
        z = self.vae.encode(pix).mode().float()
        shift = self.vae.shift_factor.to(z.device, z.dtype)
        scale = self.vae.scaling_factor.to(z.device, z.dtype)
        if fastvideo_args.vae_cpu_offload:
            self.vae.to("cpu")
        return (z - shift) * scale

    @torch.no_grad()
    def forward(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> ForwardBatch:
        latents = batch.latents
        bsz, chans, frames, h, w = latents.shape
        cond = torch.zeros((bsz, chans + 1, frames, h, w), device=latents.device, dtype=torch.float32)
        if batch.pil_image is not None:
            first_z = self._encode_first_frame(batch.pil_image, batch, fastvideo_args)
            cond[:, :chans, :1] = first_z.to(cond.device)
            cond[:, chans:, :1] = 1.0
        batch.image_latent = cond
        return batch

    def verify_input(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        del fastvideo_args
        vr = VerificationResult()
        vr.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        vr.add_check("height", batch.height, V.positive_int)
        vr.add_check("width", batch.width, V.positive_int)
        return vr

    def verify_output(self, batch: ForwardBatch, fastvideo_args: FastVideoArgs) -> VerificationResult:
        del fastvideo_args
        vr = VerificationResult()
        vr.add_check("image_latent", batch.image_latent, [V.is_tensor, V.with_dims(5)])
        return vr


class PAN2DenoisingStage(DenoisingStage):
    """Keeps the latents in fp32 across the loop; they are cast to the DiT dtype for each forward.

    Image-to-video leaves the conditioning image's latent frame out of classifier-free guidance: that frame takes the
    positive prediction, as in the reference sampler.
    """

    def finish_guidance(self, noise_pred, noise_pred_text, batch, fastvideo_args) -> torch.Tensor:
        if batch.pil_image is not None and fastvideo_args.pipeline_config.i2v_skip_first_latent_cfg:
            noise_pred[:, :, :1] = noise_pred_text[:, :, :1]
        return noise_pred

    def prepare_scheduler_model_output(self, noise_pred, state) -> torch.Tensor:
        del state
        return noise_pred.float()
