# SPDX-License-Identifier: Apache-2.0
# Adapted from SandAI-org/MAGI-2-preview (Apache-2.0), revision 073c84f2,
# inference/model/magi2_preview.py (``TransformerLayer``, ``PreAdapter``,
# ``PostAdapter``, ``Transformer``).
"""MAGI-2 Preview DiT.

A single-stream transformer over one packed sequence of video, audio and
text tokens. Each forward pass takes the flattened token sequence of every
packed sample (cond and uncond for CFG); ``seqlens`` keeps the samples from
attending to each other. Parameter names follow the released checkpoint.

Sequence parallelism shards the packed sequence across the SP group: every
per-token op runs on the local shard, attention is Ulysses (head-sharded),
and the routed experts are head-sharded the same way (expert parallelism).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from fastvideo.configs.models.dits.magi2 import Magi2PreviewConfig
from fastvideo.distributed.communication_op import sequence_model_parallel_all_gather
from fastvideo.distributed.parallel_state import get_sp_parallel_rank, get_sp_world_size
from fastvideo.logger import init_logger
from fastvideo.models.dits.base import BaseDiT
from fastvideo.models.dits.magi2.attention import Magi2Attention
from fastvideo.models.dits.magi2.layers import (NUM_MODALITIES, ElementWiseFourierEmbed, Modality, ModalityDispatcher,
                                                MultiModalityRMSNorm, get_coords)
from fastvideo.models.dits.magi2.mhc import MHCHandler
from fastvideo.models.dits.magi2.moe import Magi2MLP, Magi2MoELayer, dense_intermediate_size

logger = init_logger(__name__)


class Magi2TransformerLayer(nn.Module):

    def __init__(self, arch: Any, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITIES if layer_idx in arch.mm_layers else 1
        self.num_stream = arch.mhc_num_stream
        self.attention = Magi2Attention(hidden_size=arch.hidden_size,
                                        num_heads_q=arch.num_heads_q,
                                        num_heads_kv=arch.num_heads_kv,
                                        head_dim=arch.head_dim,
                                        num_modality=num_modality,
                                        sink_token_num=arch.sink_token_num)
        if layer_idx in arch.moe_layers:
            # MoE layers always carry three-way modality-specific shared experts.
            self.mlp: nn.Module = Magi2MoELayer(
                hidden_size=arch.hidden_size,
                num_modality=NUM_MODALITIES,
                moe_num_heads=arch.moe_num_heads,
                moe_num_experts=arch.moe_num_experts,
                moe_top_k=arch.moe_top_k,
                expert_intermediate_size=arch.moe_expert_intermediate_size,
                shared_expert_intermediate_size=arch.moe_shared_expert_intermediate_size,
                modality_specific_expert_intermediate_size=arch.moe_modality_specific_expert_intermediate_size,
                score_func=arch.moe_score_func,
                route_norm=arch.moe_route_norm,
                route_scale=arch.moe_route_scale,
                router_bias_source=arch.moe_router_bias_source)
        else:
            self.mlp = Magi2MLP(arch.hidden_size,
                                dense_intermediate_size(arch.hidden_size, arch.intermediate_factor),
                                num_modality=num_modality)

        n, c = arch.mhc_num_stream, arch.hidden_size
        f32 = torch.float32
        for site in ("attn", "mlp"):
            for kind in ("pre", "post", "res"):
                setattr(self, f"mhc_alpha_{kind}_{site}",
                        nn.Parameter(torch.full((1, ), float(arch.mhc_alpha_init), dtype=f32)))
            setattr(self, f"mhc_bias_pre_{site}", nn.Parameter(torch.empty(n, dtype=f32)))
            setattr(self, f"mhc_bias_post_{site}", nn.Parameter(torch.empty(n, dtype=f32)))
            setattr(self, f"mhc_bias_res_{site}", nn.Parameter(torch.empty(n, n, dtype=f32)))
            setattr(self, f"mhc_phi_fused_{site}", nn.Parameter(torch.empty(n * c, n + n + n * n, dtype=f32)))
        self.mhc_norm = MultiModalityRMSNorm(c * n, num_modality=num_modality, out_dtype=f32)
        self.mhc_handler = MHCHandler(n_stream=n,
                                      hidden_size=c,
                                      num_sk_iters=arch.mhc_sinkhorn_iters,
                                      sk_eps=arch.mhc_sinkhorn_eps)

    def _abh(self, kind: str, site: str, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return getattr(self, f"mhc_alpha_{kind}_{site}"), getattr(self, f"mhc_bias_{kind}_{site}"), h

    def _pre(self, s: torch.Tensor, site: str,
             modality_dispatcher: ModalityDispatcher) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        handler = self.mhc_handler
        h_pre, h_post, h_res = handler.apply_norm_and_compute_h_(
            x=handler.flatten_mstream(s),
            norm_fn=lambda t: self.mhc_norm(t, modality_dispatcher=modality_dispatcher),
            phi_fused=getattr(self, f"mhc_phi_fused_{site}"))
        sublayer_in = handler.compute_and_apply_hpre(x=s, abh_pre=self._abh("pre", site, h_pre), out_dtype=s.dtype)
        return sublayer_in, h_post, h_res

    def _post(self, s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor,
              site: str) -> torch.Tensor:
        handler = self.mhc_handler
        h_post, h_res = handler.compute_hpost_and_hres(abh_post=self._abh("post", site, h_post),
                                                       abh_res=self._abh("res", site, h_res),
                                                       out_dtype=s.dtype)
        return handler.apply_hpost_and_hres(res=s, out=out, h_post=h_post, h_res=h_res)

    def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, seqlens: list[int],
                modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        s = hidden_states.reshape(hidden_states.shape[0], self.num_stream, -1)
        attn_in, h_post, h_res = self._pre(s, "attn", modality_dispatcher)
        attn_out = self.attention(attn_in, rope, seqlens, modality_dispatcher)
        s = self._post(s, attn_out, h_post, h_res, "attn")
        mlp_in, h_post, h_res = self._pre(s, "mlp", modality_dispatcher)
        mlp_out = self.mlp(mlp_in, modality_dispatcher)
        s = self._post(s, mlp_out, h_post, h_res, "mlp")
        return s.reshape(s.shape[0], -1)


class Magi2TransformerBlock(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.layers = nn.ModuleList([Magi2TransformerLayer(arch, i) for i in range(arch.num_layers)])

    def forward(self, x: torch.Tensor, rope: torch.Tensor, seqlens: list[int],
                modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        # The residual stream is bf16 in the official model.
        x = modality_dispatcher.permute(x.to(torch.bfloat16))
        for layer in self.layers:
            x = layer(x, rope, seqlens, modality_dispatcher)
        return modality_dispatcher.inv_permute(x)


class Magi2PreAdapter(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.video_in_channels = arch.video_in_channels
        self.audio_in_channels = arch.audio_in_channels
        self.text_in_channels = arch.text_in_channels
        self.adapter_dim = arch.hidden_size * arch.mhc_num_stream
        f32 = torch.float32
        self.video_embedder = nn.Linear(arch.video_in_channels, self.adapter_dim, bias=True, dtype=f32)
        self.text_embedder = nn.Linear(arch.text_in_channels, self.adapter_dim, bias=True, dtype=f32)
        self.audio_embedder = nn.Linear(arch.audio_in_channels, self.adapter_dim, bias=True, dtype=f32)
        self.rope = ElementWiseFourierEmbed(arch.hidden_size // arch.num_heads_q)

    def forward(self, x: torch.Tensor, coords_mapping: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor,
                text_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rope = self.rope(coords_mapping)
        out = torch.zeros(x.shape[0], self.adapter_dim, device=x.device, dtype=torch.float32)
        for idx, embedder, channels in ((text_idx, self.text_embedder, self.text_in_channels),
                                        (audio_idx, self.audio_embedder, self.audio_in_channels),
                                        (video_idx, self.video_embedder, self.video_in_channels)):
            if idx.numel() > 0:
                out.index_copy_(0, idx, embedder(x.index_select(0, idx)[:, :channels]))
        return out, rope


class Magi2PostAdapter(nn.Module):

    def __init__(self, arch: Any) -> None:
        super().__init__()
        self.video_in_channels = arch.video_in_channels
        self.audio_in_channels = arch.audio_in_channels
        adapter_dim = arch.hidden_size * arch.mhc_num_stream
        f32 = torch.float32
        self.final_norm_video = MultiModalityRMSNorm(adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(adapter_dim)
        self.final_linear_video = nn.Linear(adapter_dim, arch.video_in_channels, bias=False, dtype=f32)
        self.final_linear_audio = nn.Linear(adapter_dim, arch.audio_in_channels, bias=False, dtype=f32)
        self.final_out_dim = max(arch.video_in_channels, arch.audio_in_channels)

    def forward(self, x: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.final_out_dim, device=x.device, dtype=torch.float32)
        if video_idx.numel() > 0:
            xv = self.final_norm_video(x.index_select(0, video_idx).to(self.final_norm_video.weight.dtype))
            out[:, :self.video_in_channels].index_copy_(0, video_idx, self.final_linear_video(xv).float())
        if audio_idx.numel() > 0:
            xa = self.final_norm_audio(x.index_select(0, audio_idx).to(self.final_norm_audio.weight.dtype))
            out[:, :self.audio_in_channels].index_copy_(0, audio_idx, self.final_linear_audio(xa).float())
        return out


class Magi2PreviewTransformer(BaseDiT):
    """MAGI-2 Preview transformer (``block.layers.*`` + pre/post adapters)."""

    _fsdp_shard_conditions = Magi2PreviewConfig().arch_config._fsdp_shard_conditions
    _compile_conditions = Magi2PreviewConfig().arch_config._compile_conditions
    _supported_attention_backends = Magi2PreviewConfig().arch_config._supported_attention_backends
    param_names_mapping = Magi2PreviewConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = Magi2PreviewConfig().arch_config.reverse_param_names_mapping
    lora_param_names_mapping: dict = {}
    # The 228 GB checkpoint is sliced per rank (expert parallelism), so the
    # loader stages it on the CPU instead of reading every tensor to the GPU.
    _fastvideo_stage_weights_on_cpu = True

    def __init__(self, config: Magi2PreviewConfig, hf_config: dict[str, Any] | None = None, **kwargs) -> None:
        super().__init__(config=config, hf_config=hf_config or {}, **kwargs)
        arch = config.arch_config
        self.arch = arch
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_heads_q
        self.num_channels_latents = arch.video_in_channels
        self.time_channel_dim = arch.time_channel_dim
        self.pre_adapter = Magi2PreAdapter(arch)
        self.post_adapter = Magi2PostAdapter(arch)
        self.block = Magi2TransformerBlock(arch)
        # Parameters built with an explicit fp32 dtype stay fp32 when the
        # loader casts everything else to the DiT precision.
        self._param_dtypes = {name: p.dtype for name, p in self.named_parameters()}
        self._param_dtypes.update({name: b.dtype for name, b in self.named_buffers()})
        self.__post_init__()

    def _get_parameter_dtype(self, name: str, default_dtype: torch.dtype) -> torch.dtype:
        return self._param_dtypes.get(name, default_dtype)

    def set_moe_backend(self, backend: str, deterministic: bool = False) -> None:
        """Select the routed-expert kernel (``auto``, ``triton`` or ``torch``).

        ``deterministic`` makes the Triton kernel scatter sequentially, as the
        official ``MAGI2_DETERMINISTIC=1`` does.
        """
        from fastvideo.models.dits.magi2.moe import MOE_BACKENDS, Magi2MultiHeadMoE
        if backend not in MOE_BACKENDS:
            raise ValueError(f"Unknown MoE backend {backend!r}; expected one of {MOE_BACKENDS}")
        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.backend = backend
                module.deterministic = deterministic

    def forward(self,
                hidden_states: torch.Tensor,
                encoder_hidden_states: torch.Tensor | list[torch.Tensor] | None = None,
                timestep: torch.LongTensor | None = None,
                encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
                guidance=None,
                *,
                coords_mapping: torch.Tensor,
                modality_mapping: torch.Tensor,
                seqlens: list[int],
                time_token_sequence: torch.Tensor | None = None,
                **kwargs) -> torch.Tensor:
        """Run the DiT on one packed token sequence.

        Args:
            hidden_states: ``[L, C]`` packed tokens; each row holds its
                modality's input channels, zero-padded to ``C``.
            coords_mapping: ``[L, 9]`` RoPE coordinates and size metadata.
            modality_mapping: ``[L]`` ``Modality`` ids.
            seqlens: per-sample token counts; samples never attend across.
            time_token_sequence: ``[L, time_channel_dim]`` timestep
                sinusoids written over the first channels of each token.

        Returns:
            ``[L, max(video, audio channels)]`` fp32 velocity, only meaningful
            on video and audio rows.
        """
        del encoder_hidden_states, timestep, encoder_hidden_states_image, guidance, kwargs
        x = hidden_states
        total = x.shape[0]
        seqlens = [int(s) for s in seqlens]
        if sum(seqlens) != total:
            raise ValueError(f"seqlens sum to {sum(seqlens)} but the sequence has {total} tokens")
        if time_token_sequence is None:
            time_token_sequence = x.new_zeros(total, 0)

        sp_size = get_sp_world_size()
        if sp_size > 1:
            x, coords_mapping, modality_mapping, time_token_sequence, seqlens = self._shard_for_sp(
                x, coords_mapping, modality_mapping, time_token_sequence, seqlens, sp_size)

        modality_mapping = modality_mapping.clone()
        modality_mapping[modality_mapping == Modality.TIME] = Modality.TEXT
        modality_dispatcher = ModalityDispatcher(modality_mapping, NUM_MODALITIES)
        video_idx = (modality_mapping == Modality.VIDEO).nonzero().flatten()
        audio_idx = (modality_mapping == Modality.AUDIO).nonzero().flatten()
        text_idx = (modality_mapping == Modality.TEXT).nonzero().flatten()

        x, rope = self.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx)
        if time_token_sequence.shape[-1] > 0:
            x[:, :time_token_sequence.shape[-1]] = time_token_sequence.to(x.dtype)
        x = self.block(x, rope, seqlens, modality_dispatcher)
        out = self.post_adapter(x, video_idx, audio_idx)

        if sp_size > 1:
            out = sequence_model_parallel_all_gather(out.contiguous(), dim=0)[:total]
        return out

    @staticmethod
    def _shard_for_sp(x: torch.Tensor, coords_mapping: torch.Tensor, modality_mapping: torch.Tensor,
                      time_token_sequence: torch.Tensor, seqlens: list[int],
                      sp_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Pad to a multiple of ``sp_size`` and keep this rank's contiguous shard.

        Padding rows form their own varlen segment, so they never mix with
        real tokens; every op outside attention is per-token.
        """
        total = x.shape[0]
        pad = (-total) % sp_size
        if pad:
            x = torch.cat([x, x.new_zeros(pad, x.shape[1])], dim=0)
            pad_coords = get_coords((pad, 1, 1), (pad, 1, 1), device=x.device, dtype=coords_mapping.dtype)
            coords_mapping = torch.cat([coords_mapping, pad_coords], dim=0)
            modality_mapping = torch.cat(
                [modality_mapping,
                 modality_mapping.new_full((pad, ), int(Modality.TEXT))], dim=0)
            time_token_sequence = torch.cat(
                [time_token_sequence,
                 time_token_sequence.new_zeros(pad, time_token_sequence.shape[1])], dim=0)
            seqlens = seqlens + [pad]
        shard = (total + pad) // sp_size
        start = get_sp_parallel_rank() * shard
        sl = slice(start, start + shard)
        return x[sl], coords_mapping[sl], modality_mapping[sl], time_token_sequence[sl], seqlens


EntryClass = Magi2PreviewTransformer
