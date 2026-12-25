# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

from typing import Any

import torch
import torch.nn as nn
from einops import rearrange, repeat

from fastvideo.configs.models.dits import HYWorldConfig
from fastvideo.distributed.communication_op import (
    sequence_model_parallel_all_gather_with_unpad,
    sequence_model_parallel_shard,
)
from fastvideo.distributed.parallel_state import get_sp_world_size
from fastvideo.forward_context import set_forward_context
from fastvideo.layers.layernorm import LayerNormScaleShift
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.visual_embedding import ModulateProjection, TimestepEmbedder, unpatchify
from fastvideo.models.dits.hunyuanvideo15 import HunyuanVideo15Transformer3DModel, MMDoubleStreamBlock
from fastvideo.platforms import AttentionBackendEnum

from .camera_rope import prope_qkv


class HYWorldDoubleStreamBlock(MMDoubleStreamBlock):
    """
    Extended MMDoubleStreamBlock with ProPE (Projective Positional Encoding) support
    for camera-aware attention in HY-World/WorldPlay models.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float,
        dtype: torch.dtype | None = None,
        supported_attention_backends: tuple[AttentionBackendEnum, ...] | None = None,
        prefix: str = "",
    ):
        super().__init__(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            mlp_ratio=mlp_ratio,
            dtype=dtype,
            supported_attention_backends=supported_attention_backends,
            prefix=prefix,
        )
        self.hidden_size = hidden_size

        # Zero-initialized, so that the ProPE branch starts as identity
        self.img_attn_prope_proj = ReplicatedLinear(hidden_size,
                                                    hidden_size,
                                                    params_dtype=dtype,
                                                    prefix=f"{prefix}.img_attn_prope_proj")
        nn.init.zeros_(self.img_attn_prope_proj.weight)
        nn.init.zeros_(self.img_attn_prope_proj.bias)

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        vec: torch.Tensor,
        vec_txt: torch.Tensor,
        freqs_cis: tuple,
        original_seq_len: int,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with ProPE camera conditioning.

        Args:
            img: Image/video tokens
            txt: Text tokens
            encoder_attention_mask: Text attention mask
            vec: Modulation vector of the image tokens
            vec_txt: Modulation vector of the text tokens
            freqs_cis: Rotary embedding frequencies
            original_seq_len: Original (unpadded) image sequence length
            viewmats: Camera view matrices for ProPE [B, T, 4, 4]
            Ks: Camera intrinsics for ProPE [B, T, 3, 3]

        Returns:
            Tuple of (img, txt) output tokens
        """
        (img_attn_shift, img_attn_scale, img_attn_gate, img_mlp_shift, img_mlp_scale,
         img_mlp_gate) = self.img_mod(vec).chunk(6, dim=-1)
        (txt_attn_shift, txt_attn_scale, txt_attn_gate, txt_mlp_shift, txt_mlp_scale,
         txt_mlp_gate) = self.txt_mod(vec_txt).chunk(6, dim=-1)

        img_q, img_k, img_v = self._img_qkv(
            self.img_attn_norm(img, img_attn_shift, img_attn_scale, convert_modulation_dtype=True))
        # Written out instead of self._txt_qkv(), which changes the rounding of the torch.compile'd gradients.
        txt_attn_input = self.txt_attn_norm(txt, txt_attn_shift, txt_attn_scale, convert_modulation_dtype=True)
        txt_qkv, _ = self.txt_attn_qkv(txt_attn_input)
        txt_qkv = txt_qkv.view(txt_qkv.shape[0], txt_qkv.shape[1], 3, self.num_attention_heads, -1)
        txt_q, txt_k, txt_v = txt_qkv[:, :, 0], txt_qkv[:, :, 1], txt_qkv[:, :, 2]
        txt_q = self.txt_attn_q_norm(txt_q).to(txt_q.dtype)
        txt_k = self.txt_attn_k_norm(txt_k).to(txt_k.dtype)

        # Add the camera pose through ProPE, which works on [batch, num_heads, seqlen, head_dim]
        *img_qkv_prope, apply_fn_o = prope_qkv(
            img_q.permute(0, 2, 1, 3),
            img_k.permute(0, 2, 1, 3),
            img_v.permute(0, 2, 1, 3),
            viewmats=viewmats,
            Ks=Ks,
        )
        img_q_prope, img_k_prope, img_v_prope = (x.permute(0, 2, 1, 3) for x in img_qkv_prope)

        # The metadata only carries the text padding mask; the executing
        # attention kernel is still whatever the layer's selector picked
        # (flash-attn when installed), not necessarily torch SDPA.
        from fastvideo.attention.backends.sdpa import SDPAMetadataBuilder
        attn_metadata = SDPAMetadataBuilder().build(current_timestep=0, attn_mask=encoder_attention_mask)
        with set_forward_context(current_timestep=0, attn_metadata=attn_metadata):
            img_attn, txt_attn = self.attn(img_q,
                                           img_k,
                                           img_v,
                                           original_seq_len,
                                           txt_q,
                                           txt_k,
                                           txt_v,
                                           freqs_cis=freqs_cis)
            # NOTE: Do NOT pass freqs_cis to prope attention - HY-WorldPlay does not apply RoPE to prope
            img_attn_prope, _ = self.attn(img_q_prope,
                                          img_k_prope,
                                          img_v_prope,
                                          original_seq_len,
                                          txt_q,
                                          txt_k,
                                          txt_v,
                                          freqs_cis=None)
            img_attn_prope = rearrange(img_attn_prope.flatten(2), "B L (H D) -> B H L D", H=self.num_attention_heads)
            img_attn_prope = rearrange(apply_fn_o(img_attn_prope), "B H L D -> B L (H D)")

        img_attn_out, _ = self.img_attn_proj(img_attn.view(*img_q.shape[:2], -1))
        img_attn_prope_out, _ = self.img_attn_prope_proj(img_attn_prope)
        img_attn_out = img_attn_out + img_attn_prope_out

        # Fused residual connection, normalization, and modulation, then the MLP
        img_mlp_input, img_residual = self.img_attn_residual_mlp_norm(img,
                                                                      img_attn_out,
                                                                      img_attn_gate,
                                                                      img_mlp_shift,
                                                                      img_mlp_scale,
                                                                      convert_modulation_dtype=True)
        img = self.img_mlp_residual(img_residual, self.img_mlp(img_mlp_input), img_mlp_gate)

        txt_attn_out, _ = self.txt_attn_proj(txt_attn.reshape(*txt.shape[:2], -1))
        txt_mlp_input, txt_residual = self.txt_attn_residual_mlp_norm(txt,
                                                                      txt_attn_out,
                                                                      txt_attn_gate,
                                                                      txt_mlp_shift,
                                                                      txt_mlp_scale,
                                                                      convert_modulation_dtype=True)
        txt = self.txt_mlp_residual(txt_residual, self.txt_mlp(txt_mlp_input), txt_mlp_gate)

        return img, txt


class HYWorldFinalLayer(nn.Module):
    """
    Final layer for HYWorld that uses modulate() to handle per-token conditioning.
    This matches HY-WorldPlay's FinalLayer behavior.
    """

    def __init__(self, hidden_size, patch_size, out_channels, dtype=None, prefix: str = "") -> None:
        super().__init__()
        self.norm_final = LayerNormScaleShift(hidden_size,
                                              norm_type="layer",
                                              eps=1e-6,
                                              elementwise_affine=False,
                                              dtype=dtype,
                                              prefix=f"{prefix}.norm_final")
        output_dim = patch_size[0] * patch_size[1] * patch_size[2] * out_channels
        self.linear = ReplicatedLinear(hidden_size, output_dim, params_dtype=dtype, prefix=f"{prefix}.linear")
        self.adaLN_modulation = ModulateProjection(hidden_size,
                                                   factor=2,
                                                   act_layer="silu",
                                                   dtype=dtype,
                                                   prefix=f"{prefix}.adaLN_modulation")

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(self.norm_final(x, shift, scale, convert_modulation_dtype=True))[0]


class HYWorldTransformer3DModel(HunyuanVideo15Transformer3DModel):
    r"""
    HY-World Transformer extending HunyuanVideo15 with:
    - ProPE (Projective Positional Encoding) for camera-aware attention
    - Action conditioning for interactive video generation
    """

    # Class attributes for weight loading - use HYWorld-specific mapping
    _fsdp_shard_conditions = HYWorldConfig().arch_config._fsdp_shard_conditions
    _compile_conditions = HYWorldConfig().arch_config._compile_conditions
    param_names_mapping = HYWorldConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = HYWorldConfig().arch_config.reverse_param_names_mapping

    def __init__(self, config: HYWorldConfig, hf_config: dict[str, Any]) -> None:
        super().__init__(config=config, hf_config=hf_config)

        # Replace double_blocks with HY-World version that supports ProPE
        self.double_blocks = nn.ModuleList([
            HYWorldDoubleStreamBlock(hidden_size=self.hidden_size,
                                     num_attention_heads=self.num_attention_heads,
                                     mlp_ratio=config.arch_config.mlp_ratio,
                                     dtype=None,
                                     supported_attention_backends=self._supported_attention_backends,
                                     prefix=f"{config.prefix}.double_blocks.{i}")
            for i in range(config.arch_config.num_layers)
        ])

        # Zero-initialized action embedding (starts with no effect)
        self.action_in = TimestepEmbedder(self.hidden_size,
                                          act_layer="silu",
                                          dtype=None,
                                          prefix=f"{config.prefix}.action_in")
        nn.init.zeros_(self.action_in.mlp.fc_out.weight)
        nn.init.zeros_(self.action_in.mlp.fc_out.bias)

        # Override final_layer with HYWorld version that uses per-token modulate()
        self.final_layer = HYWorldFinalLayer(hidden_size=self.hidden_size,
                                             patch_size=self.patch_size,
                                             out_channels=self.out_channels,
                                             dtype=None,
                                             prefix=f"{config.prefix}.final_layer")

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: list[torch.Tensor],
        encoder_attention_mask: list[torch.Tensor],
        action: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        timestep_txt: torch.LongTensor,
        guidance: torch.Tensor | None = None,
        timestep_r: torch.LongTensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
    ):
        """
        Forward pass with action and camera conditioning.

        Args:
            action: Action tensor for action conditioning [B, T] or [B*T]
            viewmats: Camera view matrices [B, T, 4, 4]
            Ks: Camera intrinsics [B, T, 3, 3]
            ... (other args same as parent)
        """
        image_embeds = encoder_hidden_states_image[0]
        text, text_2 = encoder_hidden_states
        text_mask, text_mask_2 = encoder_attention_mask

        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        grid = (num_frames // p_t, height // p_h, width // p_w)
        _, H, W = grid

        # NOTE: freqs_cis does NOT need sharding because FastVideo's DistributedAttention
        # uses all-to-all to gather the full sequence before applying RoPE
        freqs_cis = self._rope_freqs(grid, hidden_states.device)

        # The image modulation is per frame [B*T, C], with the action added, then per token [B, T*H*W, C]
        temb = self.time_in(timestep, timestep_r=timestep_r)
        temb_txt = self.time_in(timestep_txt, timestep_r=timestep_r)
        temb = temb + self.action_in(action.reshape(-1))
        temb = repeat(temb, "(B T) C -> B (T H W) C", B=batch_size, H=H, W=W)

        hidden_states, original_seq_len = sequence_model_parallel_shard(self.img_in(hidden_states), dim=1)
        viewmats_seq = repeat(viewmats, "B T M N->B (T H W) M N", H=H, W=W)
        Ks_seq = repeat(Ks, "B T M N->B (T H W) M N", H=H, W=W)

        # Shard viewmats, Ks, and temb for sequence parallelism (shard along sequence dim=1)
        # Note that temb in HY1.5 does not need sharding because it is per-sample modulation
        # In HYWorld, temb is per-token modulation.
        if get_sp_world_size() > 1:
            viewmats_seq, _ = sequence_model_parallel_shard(viewmats_seq, dim=1)
            Ks_seq, _ = sequence_model_parallel_shard(Ks_seq, dim=1)
            temb, _ = sequence_model_parallel_shard(temb, dim=1)
        temb = rearrange(temb, "B S C -> (B S) C")

        text = self._add_cond_type(self.txt_in(text, timestep_txt, text_mask), 0)
        text_2 = self._add_cond_type(self.txt_in_2(text_2), 1)
        image = self.image_embedder(image_embeds)
        # All-zero image embeddings mean text-to-video: zero the image tokens and mask them out
        is_t2v = bool(torch.all(image_embeds == 0))
        if is_t2v:
            image = image * 0.0
        image_mask = torch.full((batch_size, image.shape[1]), not is_t2v, dtype=torch.bool, device=text_mask.device)
        image = self._add_cond_type(image, 2)

        # Reorder each sample's condition tokens: valid image, byt5 and text tokens first, then the padding
        packed_states, packed_masks = [], []
        for img_i, img_mask_i, txt_2_i, txt_2_mask_i, txt_i, txt_mask_i in zip(image, image_mask, text_2,
                                                                               text_mask_2.bool(), text,
                                                                               text_mask.bool()):
            packed_states.append(
                torch.cat([
                    img_i[img_mask_i],
                    txt_2_i[txt_2_mask_i],
                    txt_i[txt_mask_i],
                    img_i[~img_mask_i],
                    torch.zeros_like(txt_2_i[~txt_2_mask_i]),
                    torch.zeros_like(txt_i[~txt_mask_i]),
                ]))
            mask = torch.cat([img_mask_i, txt_2_mask_i, txt_mask_i])
            packed_masks.append(torch.cat([mask[mask], mask[~mask]]))
        encoder_hidden_states = torch.stack(packed_states)
        encoder_attention_mask = torch.stack(packed_masks)

        for block in self.double_blocks:
            block_args = (hidden_states, encoder_hidden_states, encoder_attention_mask, temb, temb_txt, freqs_cis,
                          original_seq_len, viewmats_seq, Ks_seq)
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states, encoder_hidden_states = self._gradient_checkpointing_func(block, *block_args)
            else:
                hidden_states, encoder_hidden_states = block(*block_args)

        # The final layer is conditioned per token, so apply it on the sharded data and then gather
        hidden_states = self.final_layer(hidden_states, temb)
        if get_sp_world_size() > 1:
            hidden_states = hidden_states.contiguous()
        hidden_states = sequence_model_parallel_all_gather_with_unpad(hidden_states, original_seq_len, dim=1)
        return unpatchify(hidden_states, *grid, self.patch_size, self.out_channels)
