# SPDX-License-Identifier: Apache-2.0
# Adapted from Matrix-Game: https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-2/wan/modules/action_module.py

from einops import rearrange
import torch
import torch.nn as nn
import math
from torch.nn.attention.flex_attention import flex_attention, BlockMask

from fastvideo.attention import LocalAttention
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.layernorm import FP32LayerNorm, RMSNorm
from fastvideo.layers.rotary_embedding import (
    get_nd_rotary_pos_embed as _fv_get_nd_rotary_pos_embed,
    _apply_rotary_emb,
)
from fastvideo.platforms import AttentionBackendEnum

from .utils import retain_kv_with_sink

DISABLE_COMPILE = False
flex_attention = torch.compile(flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")


def _get_nd_rotary_pos_embed_matrixgame2(
    rope_dim_list,
    rope_sizes,
    theta: float = 10000.0,
    theta_rescale_factor: float = 1.0,
):
    cos, sin = _fv_get_nd_rotary_pos_embed(
        rope_dim_list,
        rope_sizes,
        theta=theta,
        theta_rescale_factor=theta_rescale_factor,
        dtype=torch.float32,
    )
    # convert from [S, D/2] to [S, D] format
    return cos.repeat_interleave(2, dim=1), sin.repeat_interleave(2, dim=1)


def _apply_rotary_emb_qk(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    start_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Slice frequencies based on offset, and convert from [S, D] (interleaved) back to [S, D/2]
    rows = slice(start_offset, start_offset + xq.shape[1])
    cos = freqs_cos[rows].to(xq.device)[:, ::2]
    sin = freqs_sin[rows].to(xq.device)[:, ::2]
    return (_apply_rotary_emb(xq, cos, sin, is_neox_style=False), _apply_rotary_emb(xk, cos, sin, is_neox_style=False))


def _padding_q_k_v(tensor: torch.Tensor, padded_length: int) -> torch.Tensor:
    pad = torch.zeros([tensor.shape[0], padded_length, *tensor.shape[2:]], device=tensor.device, dtype=tensor.dtype)
    return torch.cat([tensor, pad], dim=1)


def _padded_flex_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                           block_mask: BlockMask | None) -> torch.Tensor:
    """Causal flex attention over [B, S, H, D], padded to a multiple of 32 tokens."""
    padded_length = math.ceil(q.shape[1] / 32) * 32 - q.shape[1]
    q, k, v = (_padding_q_k_v(t, padded_length).transpose(2, 1) for t in (q, k, v))
    return flex_attention(query=q, key=k, value=v, block_mask=block_mask)[:, :, :-padded_length].transpose(2, 1)


def _get_index(kv_cache: dict[str, torch.Tensor | int], name: str) -> int:
    index = kv_cache[name]
    return int(index.item()) if isinstance(index, torch.Tensor) else int(index)


def _set_index(kv_cache: dict[str, torch.Tensor | int], name: str, value: int) -> None:
    if isinstance(kv_cache[name], torch.Tensor):
        kv_cache[name].fill_(value)
    else:
        kv_cache[name] = value


def _update_kv_cache_and_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: dict[str, torch.Tensor | int],
    attn_layer: LocalAttention,
    start_frame: int,
    num_frame_per_block: int,
    local_attn_size: int,
    sink_size: int,
    *,
    use_k_for_num_tokens: bool = False,
    store_first_only: bool = False,
    repeat_factor: int | None = None,
) -> torch.Tensor:
    """
    Update KV cache with new tokens and perform attention with cached values.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        kv_cache: Dictionary containing cache tensors and indices
        attn_layer: Attention layer to use
        start_frame: Starting frame index
        num_frame_per_block: Number of frames per block
        local_attn_size: Maximum attention window size
        use_k_for_num_tokens: If True, use k.shape[1] for num_new_tokens, else use q.shape[1]
        store_first_only: If True, only store k[:1] and v[:1] in cache (for keyboard with rope)
        repeat_factor: If provided, repeat cached k,v by this factor when retrieving (for keyboard with rope)

    Returns:
        Attention output tensor
    """
    num_new_tokens = k.shape[1] if use_k_for_num_tokens else q.shape[1]
    assert num_new_tokens == num_frame_per_block
    current_end = start_frame + num_new_tokens

    global_end_index = _get_index(kv_cache, "global_end_index")
    old_local_end_index = _get_index(kv_cache, "local_end_index")
    local_end_index = old_local_end_index + current_end - global_end_index
    num_evicted_tokens = num_new_tokens + old_local_end_index - kv_cache["k"].shape[1]
    evict = current_end > global_end_index and num_evicted_tokens > 0
    if evict:
        local_end_index -= num_evicted_tokens
    local_start_index = local_end_index - num_new_tokens

    for name in ("k", "v"):
        cache = kv_cache[name].detach()
        kv_cache[name] = cache.clone() if torch.is_grad_enabled() else cache
    if evict:
        # Roll the window left, keeping the first `sink_size` tokens in place
        for cache in (kv_cache["k"], kv_cache["v"]):
            rolled = cache[:, sink_size + num_evicted_tokens:old_local_end_index].clone()
            cache[:, sink_size:old_local_end_index - num_evicted_tokens] = rolled
    for cache, new in ((kv_cache["k"], k), (kv_cache["v"], v)):
        cache[:, local_start_index:local_end_index] = new[:cache.shape[0]] if store_first_only else new

    cached_k, cached_v = retain_kv_with_sink(
        kv_cache["k"][:, :local_end_index],
        kv_cache["v"][:, :local_end_index],
        min(local_end_index, local_attn_size),
        sink_size,
    )
    if repeat_factor is not None:
        cached_k = cached_k.repeat(repeat_factor, 1, 1, 1)
        cached_v = cached_v.repeat(repeat_factor, 1, 1, 1)

    attn = attn_layer(q, cached_k, cached_v)

    _set_index(kv_cache, "global_end_index", current_end)
    _set_index(kv_cache, "local_end_index", local_end_index)
    return attn


class ActionModule(nn.Module):
    """
    action module from https://arxiv.org/pdf/2501.08325
    """

    def __init__(
        self,
        mouse_dim_in: int = 2,
        keyboard_dim_in: int = 6,
        hidden_size: int = 128,
        img_hidden_size: int = 1536,
        keyboard_hidden_dim: int = 1024,
        mouse_hidden_dim: int = 1024,
        vae_time_compression_ratio: int = 4,
        windows_size: int = 3,
        heads_num: int = 16,
        patch_size: list | None = None,
        qk_norm: bool = True,
        qkv_bias: bool = False,
        rope_dim_list: list | None = None,
        rope_theta=256,
        mouse_qk_dim_list: list | None = None,
        enable_mouse=True,
        enable_keyboard=True,
        local_attn_size=6,
        sink_size=0,
        blocks: list | None = None,
    ):
        super().__init__()
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.enable_mouse = enable_mouse
        self.enable_keyboard = enable_keyboard

        self.rope_dim_list = rope_dim_list if rope_dim_list is not None else [8, 28, 28]
        self.rope_theta = rope_theta
        if self.enable_keyboard:
            self.keyboard_embed = nn.Sequential(
                nn.Linear(keyboard_dim_in, hidden_size, bias=True),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size, bias=True),
            )

        self.mouse_qk_dim_list = mouse_qk_dim_list if mouse_qk_dim_list is not None else [8, 28, 28]
        self.heads_num = heads_num

        def qk_norm_layer(dim: int) -> nn.Module:
            return RMSNorm(dim // heads_num, eps=1e-6) if qk_norm else nn.Identity()

        def attn_layer(dim: int) -> LocalAttention:
            return LocalAttention(num_heads=heads_num,
                                  head_size=dim // heads_num,
                                  causal=False,
                                  supported_attention_backends=(AttentionBackendEnum.FLASH_ATTN,
                                                                AttentionBackendEnum.TORCH_SDPA))

        if self.enable_mouse:
            c = mouse_hidden_dim
            self.mouse_mlp = nn.Sequential(
                nn.Linear(mouse_dim_in * vae_time_compression_ratio * windows_size + img_hidden_size, c, bias=True),
                nn.GELU(approximate="tanh"),
                nn.Linear(c, c),
                FP32LayerNorm(c, elementwise_affine=True),
            )
            self.t_qkv = ReplicatedLinear(c, c * 3, bias=qkv_bias)
            self.img_attn_q_norm = qk_norm_layer(c)
            self.img_attn_k_norm = qk_norm_layer(c)
            self.proj_mouse = ReplicatedLinear(c, img_hidden_size, bias=qkv_bias)

        if self.enable_keyboard:
            self.key_attn_q_norm = qk_norm_layer(keyboard_hidden_dim)
            self.key_attn_k_norm = qk_norm_layer(keyboard_hidden_dim)
            self.mouse_attn_q = ReplicatedLinear(img_hidden_size, keyboard_hidden_dim, bias=qkv_bias)
            self.keyboard_attn_kv = ReplicatedLinear(hidden_size * windows_size * vae_time_compression_ratio,
                                                     keyboard_hidden_dim * 2,
                                                     bias=qkv_bias)
            self.proj_keyboard = ReplicatedLinear(keyboard_hidden_dim, img_hidden_size, bias=qkv_bias)

        self.mouse_attn_layer = attn_layer(mouse_hidden_dim) if self.enable_mouse else None
        self.keyboard_attn_layer = attn_layer(keyboard_hidden_dim) if self.enable_keyboard else None

        self.vae_time_compression_ratio = vae_time_compression_ratio
        self.windows_size = windows_size
        self.patch_size = patch_size if patch_size is not None else [1, 2, 2]
        # Lazy initialization: freqs will be created on first forward pass
        self._freqs_cos = None
        self._freqs_sin = None

    def patchify(self, x, patch_size):
        """
        x : (N C T H W)
        """
        pt, ph, pw = self.patch_size
        t, h, w = x.shape[2] // pt, x.shape[3] // ph, x.shape[4] // pw
        c = x.shape[1]
        x = x.reshape(shape=(x.shape[0], c, t, pt, h, ph, w, pw))
        x = torch.einsum("nctohpwq->nthwcopq", x)
        return x.reshape(shape=(x.shape[0], t * h * w, c * pt * ph * pw))

    def unpatchify(self, x, t, h, w, patch_size):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = x.shape[2] // patch_size  # self.unpatchify_channels
        pt, ph, pw = self.patch_size
        assert t * h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], t, h, w, c, pt, ph, pw))
        x = torch.einsum("nthwcopq->nctohpwq", x)
        return x.reshape(shape=(x.shape[0], c, t * pt, h * ph, w * pw))

    def get_rotary_pos_embed(
        self,
        video_length,
        height,
        width,
        head_dim,
        rope_dim_list=None,
        start_offset=0,
    ):
        target_ndim = 3
        ndim = 5 - 2

        latents_size = [video_length + start_offset, height, width]

        if isinstance(self.patch_size, int):
            assert all(s % self.patch_size == 0 for s in latents_size), (
                f"Latent size(last {ndim} dimensions) should be divisible by patch size({self.patch_size}), "
                f"but got {latents_size}.")
            rope_sizes = [s // self.patch_size for s in latents_size]
        elif isinstance(self.patch_size, list):
            assert all(s % self.patch_size[idx] == 0 for idx, s in enumerate(latents_size)), (
                f"Latent size(last {ndim} dimensions) should be divisible by patch size({self.patch_size}), "
                f"but got {latents_size}.")
            rope_sizes = [s // self.patch_size[idx] for idx, s in enumerate(latents_size)]

        if len(rope_sizes) != target_ndim:
            rope_sizes = [1] * (target_ndim - len(rope_sizes)) + rope_sizes  # time axis

        if rope_dim_list is None:
            rope_dim_list = [head_dim // target_ndim for _ in range(target_ndim)]
        assert sum(rope_dim_list) == head_dim, ("sum(rope_dim_list) should equal to head_dim of attention layer")
        # Use Matrix-Game wrapper for FastVideo's function
        freqs_cos, freqs_sin = _get_nd_rotary_pos_embed_matrixgame2(
            rope_dim_list,
            rope_sizes,
            theta=self.rope_theta,
            theta_rescale_factor=1,
        )
        tail = -video_length * rope_sizes[1] * rope_sizes[2] // self.patch_size[0]
        return freqs_cos[tail:], freqs_sin[tail:]

    def _pad_condition(self, condition: torch.Tensor, pad_t: int, num_cached_feats: int | None) -> torch.Tensor:
        """Repeat the first action `pad_t` times in front; with a KV cache keep only the frames still needed."""
        condition = torch.cat([condition[:, 0:1, :].expand(-1, pad_t, -1), condition], dim=1)
        if num_cached_feats is not None:
            condition = condition[:, self.vae_time_compression_ratio * (num_cached_feats - self.windows_size) + pad_t:]
        return condition

    def _group_windows(self, condition: torch.Tensor, pad_t: int, num_frames: int) -> torch.Tensor:
        """Stack the action window of every latent frame: [B, num_frames, window, C]."""
        ratio = self.vae_time_compression_ratio
        return torch.stack(
            [condition[:, ratio * (i - self.windows_size) + pad_t:i * ratio + pad_t] for i in range(num_frames)], dim=1)

    def _forward_mouse(
        self,
        hidden_states: torch.Tensor,
        mouse_condition: torch.Tensor,
        *,
        is_causal: bool,
        kv_cache_mouse: dict[str, torch.Tensor] | None,
        pad_t: int,
        num_frame_per_block: int,
        block_mask_mouse: BlockMask | None,
        start_frame: int,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        N_feats: int,
        B: int,
        C: int,
        tt: int,
        th: int,
        tw: int,
    ) -> torch.Tensor:
        use_cache = is_causal and kv_cache_mouse is not None
        mouse_condition = self._pad_condition(mouse_condition, pad_t, N_feats - num_frame_per_block if use_cache else None)
        group_mouse = self._group_windows(mouse_condition, pad_t, num_frame_per_block if use_cache else tt)
        actual_num_frames = group_mouse.shape[1]  # Use actual stacked frame count

        S = th * tw
        group_mouse = group_mouse.unsqueeze(-1).expand(B, actual_num_frames, pad_t, C, S)
        group_mouse = group_mouse.permute(0, 4, 1, 2, 3).reshape(B * S, actual_num_frames, pad_t * C)
        group_mouse = self.mouse_mlp(torch.cat([hidden_states, group_mouse], dim=-1))

        mouse_qkv, _ = self.t_qkv(group_mouse)
        q, k, v = rearrange(mouse_qkv, "B L (K H D) -> K B L H D", K=3, H=self.heads_num)  # BHW F H C
        q = self.img_attn_q_norm(q).to(v)
        k = self.img_attn_k_norm(k).to(v)
        q, k = _apply_rotary_emb_qk(q, k, freqs_cis[0], freqs_cis[1], start_offset=start_frame)
        if not is_causal:
            attn = self.mouse_attn_layer(q, k, v)
        elif kv_cache_mouse is None:
            assert (q.shape[0] == k.shape[0] and q.shape[0] % S == 0)
            attn = _padded_flex_attention(q, k, v, block_mask_mouse)
        else:
            attn = _update_kv_cache_and_attend(q, k, v, kv_cache_mouse, self.mouse_attn_layer, start_frame,
                                               num_frame_per_block, self.local_attn_size, self.sink_size)
        attn = rearrange(attn, "(b S) T h d -> b (T S) (h d)", b=B)
        return self.proj_mouse(attn)[0]

    def _forward_keyboard(
        self,
        hidden_states: torch.Tensor,
        keyboard_condition: torch.Tensor,
        *,
        is_causal: bool,
        use_rope_keyboard: bool,
        kv_cache_keyboard: dict[str, torch.Tensor] | None,
        pad_t: int,
        num_frame_per_block: int,
        block_mask_keyboard: BlockMask | None,
        start_frame: int,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        N_feats: int,
        B: int,
        tt: int,
        th: int,
        tw: int,
    ) -> torch.Tensor:
        use_cache = is_causal and kv_cache_keyboard is not None
        keyboard_condition = self._pad_condition(keyboard_condition, pad_t,
                                                 N_feats - num_frame_per_block if use_cache else None)
        keyboard_condition = self.keyboard_embed(keyboard_condition)
        group_keyboard = self._group_windows(keyboard_condition, pad_t, num_frame_per_block if use_cache else tt)
        # apply cross attn
        mouse_q, _ = self.mouse_attn_q(hidden_states)
        keyboard_kv, _ = self.keyboard_attn_kv(group_keyboard.flatten(2))

        B, L, HD = mouse_q.shape
        D = HD // self.heads_num
        q = mouse_q.view(B, L, self.heads_num, D)
        B, L, _ = keyboard_kv.shape
        k, v = keyboard_kv.view(B, L, 2, self.heads_num, D).permute(2, 0, 1, 3, 4)
        q = self.key_attn_q_norm(q).to(v)
        k = self.key_attn_k_norm(k).to(v)
        S = th * tw
        # position embed
        if use_rope_keyboard:
            B, TS, H, D = q.shape
            T_ = TS // S
            q = q.view(B, T_, S, H, D).transpose(1, 2).reshape(B * S, T_, H, D)
            q, k = _apply_rotary_emb_qk(q, k, freqs_cis[0], freqs_cis[1], start_offset=start_frame)
            k = k.repeat_interleave(S, dim=0)
            v = v.repeat_interleave(S, dim=0)

        if not is_causal:
            attn = self.keyboard_attn_layer(q, k, v)
        elif kv_cache_keyboard is None:
            if use_rope_keyboard:
                assert q.shape[0] == k.shape[0] and q.shape[0] % S == 0
            attn = _padded_flex_attention(q, k, v, block_mask_keyboard)
        else:
            if use_rope_keyboard:
                assert (k.shape[0] == S)  # BS == 1 or the cache should not be saved/ load method should be modified
            attn = _update_kv_cache_and_attend(q,
                                               k,
                                               v,
                                               kv_cache_keyboard,
                                               self.keyboard_attn_layer,
                                               start_frame,
                                               num_frame_per_block,
                                               self.local_attn_size,
                                               self.sink_size,
                                               use_k_for_num_tokens=True,
                                               store_first_only=use_rope_keyboard,
                                               repeat_factor=S if use_rope_keyboard else None)
        if use_rope_keyboard:
            attn = rearrange(attn, "(B S) T H D -> B (T S) (H D)", S=S)
        else:
            attn = rearrange(attn, "B L H D -> B L (H D)")
        return self.proj_keyboard(attn)[0]

    def forward(
        self,
        x: torch.Tensor,
        tt: int,
        th: int,
        tw: int,
        mouse_condition: torch.Tensor | None = None,
        keyboard_condition: torch.Tensor | None = None,
        block_mask_mouse: BlockMask | None = None,
        block_mask_keyboard: BlockMask | None = None,
        is_causal: bool = False,
        kv_cache_mouse: dict[str, torch.Tensor] | None = None,
        kv_cache_keyboard: dict[str, torch.Tensor] | None = None,
        start_frame: int = 0,
        use_rope_keyboard: bool = True,
        num_frame_per_block: int = 3,
    ):
        """
        hidden_states: B, tt*th*tw, C
        mouse_condition: B, N_frames, C1
        keyboard_condition: B, N_frames, C2
        """
        assert use_rope_keyboard

        if mouse_condition is not None:
            mouse_condition = mouse_condition.to(device=x.device, dtype=x.dtype)
        if keyboard_condition is None:
            return x
        keyboard_condition = keyboard_condition.to(device=x.device, dtype=x.dtype)

        B, N_frames, C = keyboard_condition.shape
        assert tt * th * tw == x.shape[1]
        assert ((N_frames - 1) + self.vae_time_compression_ratio) % self.vae_time_compression_ratio == 0
        N_feats = int((N_frames - 1) / self.vae_time_compression_ratio) + 1

        # Lazy initialization of freqs on first forward pass
        if self._freqs_cos is None or self._freqs_sin is None:
            self._freqs_cos, self._freqs_sin = self.get_rotary_pos_embed(7500,
                                                                         self.patch_size[1],
                                                                         self.patch_size[2],
                                                                         64,
                                                                         self.mouse_qk_dim_list,
                                                                         start_offset=0)
        freqs_cis = (self._freqs_cos, self._freqs_sin)

        if is_causal:
            assert (N_feats == tt and kv_cache_mouse is None) or ((N_frames - 1) // self.vae_time_compression_ratio + 1
                                                                  == start_frame + num_frame_per_block)
        # For non-causal (training), we trust that the caller provides correctly shaped inputs

        common = dict(
            is_causal=is_causal,
            pad_t=self.vae_time_compression_ratio * self.windows_size,
            num_frame_per_block=num_frame_per_block,
            start_frame=start_frame,
            freqs_cis=freqs_cis,
            N_feats=N_feats,
            tt=tt,
            th=th,
            tw=tw,
        )
        hidden_states = x
        if self.enable_mouse and mouse_condition is not None:
            B, _, C = mouse_condition.shape
            attn = self._forward_mouse(
                rearrange(x, "B (T S) C -> (B S) T C", T=tt, S=th * tw),
                mouse_condition,
                kv_cache_mouse=kv_cache_mouse,
                block_mask_mouse=block_mask_mouse,
                B=B,
                C=C,
                **common,
            )
            hidden_states = x + attn

        if self.enable_keyboard:
            attn = self._forward_keyboard(
                hidden_states,
                keyboard_condition,
                use_rope_keyboard=use_rope_keyboard,
                kv_cache_keyboard=kv_cache_keyboard,
                block_mask_keyboard=block_mask_keyboard,
                B=B,
                **common,
            )
            hidden_states = hidden_states + attn
        return hidden_states
