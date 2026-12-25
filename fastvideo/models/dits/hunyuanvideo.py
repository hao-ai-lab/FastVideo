# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
import torch.nn as nn

from fastvideo.attention import DistributedAttention, LocalAttention
from fastvideo.configs.models.dits import HunyuanVideoConfig
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_shard,
)
from fastvideo.forward_context import set_forward_context
from fastvideo.layers.layernorm import LayerNormScaleShift, ScaleResidual, ScaleResidualLayerNormScaleShift
from fastvideo.layers.linear import ReplicatedLinear
# TODO(will-PY-refactor): RMSNorm ....
from fastvideo.layers.mlp import MLP
from fastvideo.layers.rotary_embedding import get_rotary_pos_embed
from fastvideo.layers.visual_embedding import ModulateProjection, PatchEmbed, TimestepEmbedder, unpatchify
from fastvideo.models.dits.base import BaseDiT
from fastvideo.platforms import AttentionBackendEnum


def _split_qkv(qkv: torch.Tensor, num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a fused (B, S, 3*D) projection into (B, S, H, D_h) query, key and value."""
    qkv = qkv.view(qkv.shape[0], qkv.shape[1], 3, num_heads, -1)
    return qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]


class HunyuanRMSNorm(nn.Module):
    """RMSNorm computed in fp32, with an optional learnable scale."""

    def __init__(
        self,
        dim: int,
        elementwise_affine=True,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def _norm(self, x) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if hasattr(self, "weight"):
            output = output * self.weight
        return output


class MMDoubleStreamBlock(nn.Module):
    """
    A multimodal DiT block with separate modulation for text and image/video,
    using distributed attention and linear layers.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float,
        dtype: torch.dtype | None = None,
        supported_attention_backends: tuple[AttentionBackendEnum, ...]
        | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.deterministic = False
        self.num_attention_heads = num_attention_heads
        head_dim = hidden_size // num_attention_heads
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        norm_kwargs: dict[str, Any] = {"norm_type": "layer", "elementwise_affine": False, "dtype": dtype}

        # Image stream
        self.img_mod = ModulateProjection(hidden_size,
                                          factor=6,
                                          act_layer="silu",
                                          dtype=dtype,
                                          prefix=f"{prefix}.img_mod")
        self.img_attn_norm = LayerNormScaleShift(hidden_size, **norm_kwargs)
        self.img_attn_residual_mlp_norm = ScaleResidualLayerNormScaleShift(hidden_size, **norm_kwargs)
        self.img_mlp_residual = ScaleResidual()
        self.img_attn_qkv = ReplicatedLinear(hidden_size,
                                             hidden_size * 3,
                                             params_dtype=dtype,
                                             prefix=f"{prefix}.img_attn_qkv")
        self.img_attn_q_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.img_attn_k_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.img_attn_proj = ReplicatedLinear(hidden_size,
                                              hidden_size,
                                              params_dtype=dtype,
                                              prefix=f"{prefix}.img_attn_proj")
        self.img_mlp = MLP(hidden_size, mlp_hidden_dim, bias=True, dtype=dtype, prefix=f"{prefix}.img_mlp")

        # Text stream
        self.txt_mod = ModulateProjection(hidden_size,
                                          factor=6,
                                          act_layer="silu",
                                          dtype=dtype,
                                          prefix=f"{prefix}.txt_mod")
        self.txt_attn_norm = LayerNormScaleShift(hidden_size, **norm_kwargs)
        self.txt_attn_residual_mlp_norm = ScaleResidualLayerNormScaleShift(hidden_size, **norm_kwargs)
        self.txt_mlp_residual = ScaleResidual()
        self.txt_attn_qkv = ReplicatedLinear(hidden_size, hidden_size * 3, params_dtype=dtype)
        self.txt_attn_q_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.txt_attn_k_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.txt_attn_proj = ReplicatedLinear(hidden_size, hidden_size, params_dtype=dtype)
        self.txt_mlp = MLP(hidden_size, mlp_hidden_dim, bias=True, dtype=dtype)

        self.attn = DistributedAttention(num_heads=num_attention_heads,
                                         head_size=head_dim,
                                         causal=False,
                                         supported_attention_backends=supported_attention_backends,
                                         prefix=f"{prefix}.attn")

    def _img_qkv(self, img_attn_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = _split_qkv(self.img_attn_qkv(img_attn_input)[0], self.num_attention_heads)
        return self.img_attn_q_norm(q).to(v), self.img_attn_k_norm(k).to(v), v

    def _txt_qkv(self, txt_attn_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = _split_qkv(self.txt_attn_qkv(txt_attn_input)[0], self.num_attention_heads)
        return self.txt_attn_q_norm(q).to(q.dtype), self.txt_attn_k_norm(k).to(k.dtype), v

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        vec: torch.Tensor,
        freqs_cis: tuple,
        original_seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Broadcast per-example conditioning over tokens, not over the batch.
        (img_attn_shift, img_attn_scale, img_attn_gate, img_mlp_shift, img_mlp_scale,
         img_mlp_gate) = self.img_mod(vec).unsqueeze(1).chunk(6, dim=-1)
        (txt_attn_shift, txt_attn_scale, txt_attn_gate, txt_mlp_shift, txt_mlp_scale,
         txt_mlp_gate) = self.txt_mod(vec).unsqueeze(1).chunk(6, dim=-1)

        img_q, img_k, img_v = self._img_qkv(self.img_attn_norm(img, img_attn_shift, img_attn_scale))
        txt_q, txt_k, txt_v = self._txt_qkv(self.txt_attn_norm(txt, txt_attn_shift, txt_attn_scale))
        img_attn, txt_attn = self.attn(img_q, img_k, img_v, original_seq_len, txt_q, txt_k, txt_v, freqs_cis=freqs_cis)

        # Fused residual connection, normalization, and modulation, then the MLP
        img_attn_out, _ = self.img_attn_proj(img_attn.reshape(*img_q.shape[:2], -1))
        img_mlp_input, img_residual = self.img_attn_residual_mlp_norm(img, img_attn_out, img_attn_gate, img_mlp_shift,
                                                                      img_mlp_scale)
        img = self.img_mlp_residual(img_residual, self.img_mlp(img_mlp_input), img_mlp_gate)

        txt_attn_out, _ = self.txt_attn_proj(txt_attn.reshape(*txt_q.shape[:2], -1))
        txt_mlp_input, txt_residual = self.txt_attn_residual_mlp_norm(txt, txt_attn_out, txt_attn_gate, txt_mlp_shift,
                                                                      txt_mlp_scale)
        txt = self.txt_mlp_residual(txt_residual, self.txt_mlp(txt_mlp_input), txt_mlp_gate)

        return img, txt


class MMSingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers using distributed attention
    and tensor parallelism.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float = 4.0,
        dtype: torch.dtype | None = None,
        supported_attention_backends: tuple[AttentionBackendEnum, ...]
        | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.deterministic = False
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        head_dim = hidden_size // num_attention_heads
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)

        # Combined QKV and MLP input projection
        self.linear1 = ReplicatedLinear(hidden_size,
                                        hidden_size * 3 + self.mlp_hidden_dim,
                                        params_dtype=dtype,
                                        prefix=f"{prefix}.linear1")
        # Combined projection and MLP output
        self.linear2 = ReplicatedLinear(hidden_size + self.mlp_hidden_dim,
                                        hidden_size,
                                        params_dtype=dtype,
                                        prefix=f"{prefix}.linear2")

        self.q_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.k_norm = HunyuanRMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.input_norm_scale_shift = LayerNormScaleShift(hidden_size,
                                                          norm_type="layer",
                                                          eps=1e-6,
                                                          elementwise_affine=False,
                                                          dtype=dtype)
        self.output_residual = ScaleResidual()
        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = ModulateProjection(hidden_size,
                                             factor=3,
                                             act_layer="silu",
                                             dtype=dtype,
                                             prefix=f"{prefix}.modulation")
        self.attn = DistributedAttention(num_heads=num_attention_heads,
                                         head_size=head_dim,
                                         causal=False,
                                         supported_attention_backends=supported_attention_backends,
                                         prefix=f"{prefix}.attn")

    def forward(
        self,
        x: torch.Tensor,
        vec: torch.Tensor,
        txt_len: int,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        original_seq_len: int | None = None,
    ) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = self.modulation(vec).unsqueeze(1).chunk(3, dim=-1)
        linear1_out, _ = self.linear1(self.input_norm_scale_shift(x, mod_shift, mod_scale))
        qkv, mlp = torch.split(linear1_out, [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1)

        q, k, v = _split_qkv(qkv, self.num_attention_heads)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)

        # The text tokens are the last txt_len of the sequence
        img_attn_output, txt_attn_output = self.attn(q[:, :-txt_len],
                                                     k[:, :-txt_len],
                                                     v[:, :-txt_len],
                                                     original_seq_len,
                                                     q[:, -txt_len:],
                                                     k[:, -txt_len:],
                                                     v[:, -txt_len:],
                                                     freqs_cis=freqs_cis)
        attn_output = torch.cat((img_attn_output, txt_attn_output), dim=1).view(*q.shape[:2], -1)

        output, _ = self.linear2(torch.cat((attn_output, self.mlp_act(mlp)), dim=-1))
        return self.output_residual(x, output, mod_gate)


class HunyuanVideoTransformer3DModel(BaseDiT):
    """
    HunyuanVideo Transformer backbone adapted for distributed training.

    This implementation uses distributed attention and linear layers for efficient
    parallel processing across multiple GPUs.

    Based on the architecture from:
    - Flux.1: https://github.com/black-forest-labs/flux
    - MMDiT: http://arxiv.org/abs/2403.03206
    """
    # PY: we make the input args the same as HF config

    # shard single stream, double stream blocks, and refiner_blocks
    _fsdp_shard_conditions = HunyuanVideoConfig()._fsdp_shard_conditions
    _compile_conditions = HunyuanVideoConfig()._compile_conditions
    _supported_attention_backends = HunyuanVideoConfig()._supported_attention_backends
    param_names_mapping = HunyuanVideoConfig().param_names_mapping
    reverse_param_names_mapping = HunyuanVideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = HunyuanVideoConfig().lora_param_names_mapping

    def __init__(self, config: HunyuanVideoConfig, hf_config: dict[str, Any]):
        super().__init__(config=config, hf_config=hf_config)

        self.patch_size = [config.patch_size_t, config.patch_size, config.patch_size]
        self.in_channels = config.in_channels
        self.num_channels_latents = config.num_channels_latents
        self.out_channels = config.in_channels if config.out_channels is None else config.out_channels
        self.unpatchify_channels = self.out_channels
        self.guidance_embeds = config.guidance_embeds
        self.rope_dim_list = list(config.rope_axes_dim)
        self.rope_theta = config.rope_theta
        self.text_states_dim = config.text_embed_dim
        self.text_states_dim_2 = config.pooled_projection_dim
        # TODO(will): hack?
        self.dtype = config.dtype

        pe_dim = config.hidden_size // config.num_attention_heads
        if sum(config.rope_axes_dim) != pe_dim:
            raise ValueError(f"Got {config.rope_axes_dim} but expected positional dim {pe_dim}")

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads

        self.img_in = PatchEmbed(self.patch_size,
                                 self.in_channels,
                                 self.hidden_size,
                                 dtype=config.dtype,
                                 prefix=f"{config.prefix}.img_in")
        self.txt_in = SingleTokenRefiner(self.text_states_dim,
                                         config.hidden_size,
                                         config.num_attention_heads,
                                         depth=config.num_refiner_layers,
                                         dtype=config.dtype,
                                         prefix=f"{config.prefix}.txt_in")
        self.time_in = TimestepEmbedder(self.hidden_size,
                                        act_layer="silu",
                                        dtype=config.dtype,
                                        prefix=f"{config.prefix}.time_in")
        self.vector_in = MLP(self.text_states_dim_2,
                             self.hidden_size,
                             self.hidden_size,
                             act_type="silu",
                             dtype=config.dtype,
                             prefix=f"{config.prefix}.vector_in")
        self.guidance_in = (TimestepEmbedder(
            self.hidden_size, act_layer="silu", dtype=config.dtype, prefix=f"{config.prefix}.guidance_in")
                            if self.guidance_embeds else None)

        self.double_blocks = nn.ModuleList([
            MMDoubleStreamBlock(config.hidden_size,
                                config.num_attention_heads,
                                mlp_ratio=config.mlp_ratio,
                                dtype=config.dtype,
                                supported_attention_backends=self._supported_attention_backends,
                                prefix=f"{config.prefix}.double_blocks.{i}") for i in range(config.num_layers)
        ])
        self.single_blocks = nn.ModuleList([
            MMSingleStreamBlock(config.hidden_size,
                                config.num_attention_heads,
                                mlp_ratio=config.mlp_ratio,
                                dtype=config.dtype,
                                supported_attention_backends=self._supported_attention_backends,
                                prefix=f"{config.prefix}.single_blocks.{i+config.num_layers}")
            for i in range(config.num_single_layers)
        ])
        self.final_layer = FinalLayer(config.hidden_size,
                                      self.patch_size,
                                      self.out_channels,
                                      dtype=config.dtype,
                                      prefix=f"{config.prefix}.final_layer")

        self.__post_init__()

    # TODO: change the input the FORWAD_BACTCH Dict
    # TODO: change output to a dict
    def forward(self,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | list[torch.Tensor],
                timestep: torch.LongTensor,
                encoder_hidden_states_image: torch.Tensor | list[torch.Tensor]
                | None = None,
                guidance=None,
                **kwargs):
        """
        Args:
            hidden_states: Input image/video latents [B, C, T, H, W]
            encoder_hidden_states: Text embeddings [B, L, D]
            timestep: Diffusion timestep
            guidance: Guidance scale for CFG
        """
        if guidance is None:
            guidance = torch.tensor([6016.0], device=hidden_states.device, dtype=hidden_states.dtype)

        # Split text embeddings - first token is global, rest are per-token
        if isinstance(encoder_hidden_states, torch.Tensor):
            txt = encoder_hidden_states[:, 1:]
            text_states_2 = encoder_hidden_states[:, 0, :self.text_states_dim_2]
        else:
            txt = encoder_hidden_states[0]
            text_states_2 = encoder_hidden_states[1]

        _, _, ot, oh, ow = hidden_states.shape  # codespell:ignore
        tt = ot // self.patch_size[0]  # codespell:ignore
        th, tw = oh // self.patch_size[1], ow // self.patch_size[2]

        freqs_cos, freqs_sin = get_rotary_pos_embed((tt, th, tw), self.hidden_size, self.num_attention_heads,
                                                    self.rope_dim_list, self.rope_theta)
        freqs_cis = (freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device))

        vec = self.time_in(timestep) + self.vector_in(text_states_2)
        if self.guidance_in:
            vec = vec + self.guidance_in(guidance)

        img, original_seq_len = sequence_model_parallel_shard(self.img_in(hidden_states), dim=1)
        txt = self.txt_in(txt, timestep)
        txt_seq_len = txt.shape[1]
        img_seq_len = img.shape[1]

        for block in self.double_blocks:
            img, txt = block(img, txt, vec, freqs_cis, original_seq_len)
        # Merge txt and img to pass through single stream blocks
        x = torch.cat((img, txt), 1)
        for block in self.single_blocks:
            x = block(x, vec, txt_seq_len, freqs_cis, original_seq_len)

        img = sequence_model_parallel_all_gather_with_unpad(x[:, :img_seq_len, ...], original_seq_len, dim=1)
        return unpatchify(self.final_layer(img, vec), tt, th, tw, self.patch_size, self.out_channels)


class SingleTokenRefiner(nn.Module):
    """
    A token refiner that processes text embeddings with attention to improve
    their representation for cross-attention with image features.
    """

    def __init__(
        self,
        in_channels,
        hidden_size,
        num_attention_heads,
        depth=2,
        qkv_bias=True,
        dtype=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.input_embedder = ReplicatedLinear(in_channels,
                                               hidden_size,
                                               params_dtype=dtype,
                                               prefix=f"{prefix}.input_embedder")
        self.t_embedder = TimestepEmbedder(hidden_size, act_layer="silu", dtype=dtype, prefix=f"{prefix}.t_embedder")
        self.c_embedder = MLP(in_channels,
                              hidden_size,
                              hidden_size,
                              act_type="silu",
                              dtype=dtype,
                              prefix=f"{prefix}.c_embedder")
        self.refiner_blocks = nn.ModuleList([
            IndividualTokenRefinerBlock(
                hidden_size,
                num_attention_heads,
                qkv_bias=qkv_bias,
                dtype=dtype,
                prefix=f"{prefix}.refiner_blocks.{i}",
            ) for i in range(depth)
        ])

    def forward(self, x, t):
        # Condition on the timestep and the mean text embedding
        c = self.t_embedder(t) + self.c_embedder(torch.mean(x, dim=1))
        x, _ = self.input_embedder(x)
        for block in self.refiner_blocks:
            x = block(x, c)
        return x


class IndividualTokenRefinerBlock(nn.Module):
    """
    A transformer block for refining individual tokens with self-attention.
    """

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        dtype=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads

        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=True, dtype=dtype)
        self.self_attn_qkv = ReplicatedLinear(hidden_size,
                                              hidden_size * 3,
                                              bias=qkv_bias,
                                              params_dtype=dtype,
                                              prefix=f"{prefix}.self_attn_qkv")
        self.self_attn_proj = ReplicatedLinear(hidden_size,
                                               hidden_size,
                                               bias=qkv_bias,
                                               params_dtype=dtype,
                                               prefix=f"{prefix}.self_attn_proj")

        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=True, dtype=dtype)
        self.mlp = MLP(hidden_size,
                       int(hidden_size * mlp_ratio),
                       bias=True,
                       act_type="silu",
                       dtype=dtype,
                       prefix=f"{prefix}.mlp")
        self.adaLN_modulation = ModulateProjection(hidden_size,
                                                   factor=2,
                                                   act_layer="silu",
                                                   dtype=dtype,
                                                   prefix=f"{prefix}.adaLN_modulation")
        self.attn = LocalAttention(
            num_heads=num_attention_heads,
            head_size=hidden_size // num_attention_heads,
            # TODO: remove hardcode
            supported_attention_backends=(AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA),
        )

    def forward(self, x, c, mask=None):
        """`mask` marks the valid tokens; None attends under the caller's forward context."""
        gate_msa, gate_mlp = self.adaLN_modulation(c).chunk(2, dim=-1)

        q, k, v = _split_qkv(self.self_attn_qkv(self.norm1(x))[0], self.num_attention_heads)
        if mask is None:
            attn_output = self.attn(q, k, v)  # [B, L, H, D]
        else:
            from fastvideo.attention.backends.sdpa import SDPAMetadataBuilder
            attn_metadata = SDPAMetadataBuilder().build(current_timestep=0, attn_mask=mask)
            with set_forward_context(current_timestep=0, attn_metadata=attn_metadata):
                attn_output = self.attn(q, k, v)
        attn_out, _ = self.self_attn_proj(attn_output.reshape(*q.shape[:2], -1))
        x = x + attn_out * gate_msa.unsqueeze(1)

        return x + self.mlp(self.norm2(x)) * gate_mlp.unsqueeze(1)


class FinalLayer(nn.Module):
    """
    The final layer of DiT that projects features to pixel space.
    """

    def __init__(self, hidden_size, patch_size, out_channels, dtype=None, prefix: str = "") -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False, dtype=dtype)
        output_dim = patch_size[0] * patch_size[1] * patch_size[2] * out_channels
        self.linear = ReplicatedLinear(hidden_size, output_dim, params_dtype=dtype, prefix=f"{prefix}.linear")
        self.adaLN_modulation = ModulateProjection(hidden_size,
                                                   factor=2,
                                                   act_layer="silu",
                                                   dtype=dtype,
                                                   prefix=f"{prefix}.adaLN_modulation")

    def forward(self, x, c):
        # The HF checkpoint stores scale before shift here, unlike the other modulations
        scale, shift = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.norm_final(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)[0]


# Entry point for model registry
EntryClass = HunyuanVideoTransformer3DModel
