# SPDX-License-Identifier: Apache-2.0

import torch

from fastvideo.attention.selector import effective_attention_backend
from fastvideo.layers.layernorm import LayerNormScaleShift
from fastvideo.models.wan.transformer import WanTimeTextImageEmbedding, WanTransformer3DModel, WanTransformerBlock
from fastvideo.platforms import AttentionBackendEnum


class AnyFlowTimeTextEmbedding(WanTimeTextImageEmbedding):
    def forward(self, timestep, encoder_hidden_states, encoder_hidden_states_image=None, timestep_seq_len=None,
                r_timestep=None):
        if r_timestep is None:
            raise ValueError("AnyFlow requires a target timestep for every denoising step")
        delta_timestep = r_timestep if self._r_embedder_deltatime_type == "r" else timestep - r_timestep
        source = self.time_embedder(timestep, timestep_seq_len).type_as(encoder_hidden_states)
        target = self.delta_embedder(delta_timestep, timestep_seq_len).type_as(encoder_hidden_states)
        gate = self._r_embedder_gate.to(target.dtype)
        embedding = (1 - gate) * source + gate * target
        return embedding, self.time_modulation(embedding), self.text_embedder(encoder_hidden_states), None


class AnyFlowResidualNorm(torch.nn.Module):
    def __init__(self, norm: torch.nn.Module) -> None:
        super().__init__()
        self.norm = norm

    def forward(self, residual, update, gate, shift, scale):
        # The residual rounds before normalization; modulation uses the unrounded FP32 norm.
        residual = (residual + update if isinstance(gate, int) else
                    (residual.float() + update * gate).to(residual.dtype))
        normalized = self.norm(residual.float())
        if scale is not None:
            normalized = normalized * (1 + scale) + shift
        return normalized, residual


class AnyFlowOutputNorm(LayerNormScaleShift):
    def forward(self, x, shift, scale, convert_modulation_dtype=False):
        return super().forward(x.float(), shift, scale, convert_modulation_dtype).to(x.dtype)


class AnyFlowTransformerBlock(WanTransformerBlock):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.self_attn_residual_norm = AnyFlowResidualNorm(self.self_attn_residual_norm.norm)
        self.cross_attn_residual_norm = AnyFlowResidualNorm(self.cross_attn_residual_norm.norm)


class AnyFlowTransformer3DModel(WanTransformer3DModel):
    condition_embedder_cls = AnyFlowTimeTextEmbedding
    dense_block_cls = AnyFlowTransformerBlock
    output_norm_cls = AnyFlowOutputNorm
    _supported_attention_backends = (AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.FLASH_ATTN,
                                     AttentionBackendEnum.FLASHINFER, AttentionBackendEnum.SAGE_ATTN)

    def __init__(self, config, hf_config) -> None:
        backend = effective_attention_backend(config)
        if backend == AttentionBackendEnum.VIDEO_SPARSE_ATTN:
            raise ValueError("AnyFlow uses dense Wan attention; select a dense attention backend")
        super().__init__(config, hf_config)
        norm_groups = tuple(f"blocks.{i}.self_attn_residual_norm.norm" for i in range(len(self.blocks)))
        self._keep_in_fp32_modules = ("condition_embedder.time_embedder", *norm_groups)

    def _get_parameter_dtype(self, name: str, default_dtype: torch.dtype) -> torch.dtype:
        if name.endswith("scale_shift_table") or name.startswith("condition_embedder.time_embedder."):
            return torch.float32
        if ".self_attn_residual_norm.norm." in name:
            return torch.float32
        return default_dtype

    def materialize_non_persistent_buffers(self, device: torch.device, dtype: torch.dtype | None = None) -> None:
        self.condition_embedder._r_embedder_gate = torch.tensor(self.config.r_embedder_gate_value,
                                                                device=device,
                                                                dtype=torch.float32)


EntryClass = AnyFlowTransformer3DModel
