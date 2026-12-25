# SPDX-License-Identifier: Apache-2.0
# Adapted from Matrix-Game-3.0: https://github.com/SkyworkAI/Matrix-Game/blob/main/Matrix-Game-3/wan/modules/action_module.py

from einops import rearrange
import torch
import torch.nn as nn

from fastvideo.attention import LocalAttention
from fastvideo.layers.linear import ReplicatedLinear
from fastvideo.layers.layernorm import FP32LayerNorm
from fastvideo.layers.rotary_embedding import _apply_rotary_emb, get_nd_rotary_pos_embed
from fastvideo.platforms import AttentionBackendEnum


class WanRMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        # In the checkpoint, but forward does not apply it.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def _apply_rotary_emb_qk(q: torch.Tensor, k: torch.Tensor,
                         freqs_cis: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    # Every other column: get_rotary_pos_embed repeats each one.
    cos, sin = (table[:q.shape[1], ::2] for table in freqs_cis)
    return (_apply_rotary_emb(q, cos, sin, is_neox_style=False), _apply_rotary_emb(k, cos, sin, is_neox_style=False))


def _apply_rope_after_memory(q: torch.Tensor, k: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor],
                             mem_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``mem_len`` leading memory frames and the predicted frames each start at position 0."""
    if mem_len == 0:
        return _apply_rotary_emb_qk(q, k, freqs_cis)
    q_mem, k_mem = _apply_rotary_emb_qk(q[:, :mem_len], k[:, :mem_len], freqs_cis)
    q_pred, k_pred = _apply_rotary_emb_qk(q[:, mem_len:], k[:, mem_len:], freqs_cis)
    return torch.cat([q_mem, q_pred], dim=1), torch.cat([k_mem, k_pred], dim=1)


class MatrixGame3ActionModule(nn.Module):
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
        blocks: list | None = None,
    ):
        super().__init__()
        self.enable_mouse = enable_mouse
        self.enable_keyboard = enable_keyboard
        self.rope_dim_list = rope_dim_list if rope_dim_list is not None else [8, 28, 28]
        self.rope_theta = rope_theta
        self.mouse_qk_dim_list = mouse_qk_dim_list if mouse_qk_dim_list is not None else [8, 28, 28]
        self.heads_num = heads_num
        self.vae_time_compression_ratio = vae_time_compression_ratio
        self.windows_size = windows_size
        self.patch_size = patch_size if patch_size is not None else [1, 2, 2]
        # Lazy initialization: freqs will be created on first forward pass
        self._freqs_cos = None
        self._freqs_sin = None

        def make_norm(hidden_dim: int) -> nn.Module:
            return WanRMSNorm(hidden_dim // heads_num, eps=1e-6) if qk_norm else nn.Identity()

        def make_attention(hidden_dim: int) -> LocalAttention:
            return LocalAttention(
                num_heads=heads_num, head_size=hidden_dim // heads_num, causal=False,
                supported_attention_backends=(AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TORCH_SDPA))

        window = windows_size * vae_time_compression_ratio
        if enable_keyboard:
            self.keyboard_embed = nn.Sequential(nn.Linear(keyboard_dim_in, hidden_size, bias=True), nn.SiLU(),
                                                nn.Linear(hidden_size, hidden_size, bias=True))
        if enable_mouse:
            self.mouse_mlp = nn.Sequential(
                nn.Linear(mouse_dim_in * window + img_hidden_size, mouse_hidden_dim, bias=True),
                nn.GELU(approximate="tanh"), nn.Linear(mouse_hidden_dim, mouse_hidden_dim),
                FP32LayerNorm(mouse_hidden_dim, elementwise_affine=True))
            self.t_qkv = ReplicatedLinear(mouse_hidden_dim, mouse_hidden_dim * 3, bias=qkv_bias)
            self.img_attn_q_norm = make_norm(mouse_hidden_dim)
            self.img_attn_k_norm = make_norm(mouse_hidden_dim)
            self.proj_mouse = ReplicatedLinear(mouse_hidden_dim, img_hidden_size, bias=qkv_bias)
        if enable_keyboard:
            self.key_attn_q_norm = make_norm(keyboard_hidden_dim)
            self.key_attn_k_norm = make_norm(keyboard_hidden_dim)
            self.mouse_attn_q = ReplicatedLinear(img_hidden_size, keyboard_hidden_dim, bias=qkv_bias)
            self.keyboard_attn_kv = ReplicatedLinear(hidden_size * window, keyboard_hidden_dim * 2, bias=qkv_bias)
            self.proj_keyboard = ReplicatedLinear(keyboard_hidden_dim, img_hidden_size, bias=qkv_bias)
        self.mouse_attn_layer = make_attention(mouse_hidden_dim) if enable_mouse else None
        self.keyboard_attn_layer = make_attention(keyboard_hidden_dim) if enable_keyboard else None

    def patchify(self, x, patch_size):
        """
        x : (N C T H W)
        """
        pt, ph, pw = self.patch_size
        return rearrange(x, "n c (t pt) (h ph) (w pw) -> n (t h w) (c pt ph pw)", pt=pt, ph=ph, pw=pw)

    def unpatchify(self, x, t, h, w, patch_size):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        pt, ph, pw = self.patch_size
        assert t * h * w == x.shape[1]
        x = x.reshape(x.shape[0], t, h, w, x.shape[2] // patch_size, pt, ph, pw)
        return rearrange(x, "n t h w c pt ph pw -> n c (t pt) (h ph) (w pw)")

    def get_rotary_pos_embed(self, video_length, height, width, head_dim, rope_dim_list=None):
        latents_size = [video_length, height, width]
        assert all(size % patch == 0 for size, patch in zip(latents_size, self.patch_size, strict=True)), (
            f"Latent size(last 3 dimensions) should be divisible by patch size({self.patch_size}), "
            f"but got {latents_size}.")
        rope_sizes = [size // patch for size, patch in zip(latents_size, self.patch_size, strict=True)]
        if rope_dim_list is None:
            rope_dim_list = [head_dim // 3] * 3
        assert sum(rope_dim_list) == head_dim, "sum(rope_dim_list) should equal to head_dim of attention layer"
        cos, sin = get_nd_rotary_pos_embed(rope_dim_list, rope_sizes, theta=self.rope_theta, theta_rescale_factor=1,
                                           dtype=torch.float32)
        start = -video_length * rope_sizes[1] * rope_sizes[2] // self.patch_size[0]
        return cos.repeat_interleave(2, dim=1)[start:], sin.repeat_interleave(2, dim=1)[start:]

    def _group_condition(self, condition: torch.Tensor, memory: torch.Tensor | None, num_feats: int,
                         embed) -> tuple[torch.Tensor, int]:
        """The window of (front-padded) pixel frames that ends at each latent frame, after the memory frames.

        Returns ``[B, memory + num_feats, window * C]`` and the number of memory frames.
        """
        ratio = self.vae_time_compression_ratio
        window = ratio * self.windows_size
        condition = embed(torch.cat([condition[:, 0:1].expand(-1, window, -1), condition], dim=1))
        groups = torch.stack([condition[:, ratio * i:ratio * i + window] for i in range(num_feats)], dim=1)
        if memory is None:
            return groups.flatten(2), 0
        memory = embed(memory.to(device=groups.device, dtype=groups.dtype)).unsqueeze(2).expand(-1, -1, window, -1)
        return torch.cat([memory, groups], dim=1).flatten(2), memory.shape[1]

    def forward(
        self,
        x: torch.Tensor,
        tt: int,
        th: int,
        tw: int,
        mouse_condition: torch.Tensor | None = None,
        keyboard_condition: torch.Tensor | None = None,
        mouse_cond_memory: torch.Tensor | None = None,
        keyboard_cond_memory: torch.Tensor | None = None,
    ):
        """
        hidden_states: B, tt*th*tw, C
        mouse_condition: B, N_frames, C1
        keyboard_condition: B, N_frames, C2
        """
        if keyboard_condition is None:
            return x
        keyboard_condition = keyboard_condition.to(device=x.device, dtype=x.dtype)

        S = th * tw
        assert tt * S == x.shape[1]
        ratio = self.vae_time_compression_ratio
        num_frames = keyboard_condition.shape[1]
        assert (num_frames - 1) % ratio == 0 or num_frames % ratio == 0
        num_feats = (num_frames - 1) // ratio + 1 if (num_frames - 1) % ratio == 0 else num_frames // ratio

        # Lazy initialization of freqs
        if self._freqs_cos is None or self._freqs_sin is None or self._freqs_cos.device != x.device:
            cos, sin = self.get_rotary_pos_embed(7500, self.patch_size[1], self.patch_size[2], 64,
                                                 self.mouse_qk_dim_list)
            self._freqs_cos, self._freqs_sin = cos.to(x.device), sin.to(x.device)
        freqs_cis = (self._freqs_cos, self._freqs_sin)

        hidden_states = x
        if self.enable_mouse and mouse_condition is not None:
            mouse_condition = mouse_condition.to(device=x.device, dtype=x.dtype)
            mouse, mem_len = self._group_condition(mouse_condition, mouse_cond_memory, num_feats, lambda c: c)
            frames = rearrange(x, "B (T S) C -> (B S) T C", S=S)
            mouse_qkv, _ = self.t_qkv(self.mouse_mlp(torch.cat([frames, mouse.repeat_interleave(S, dim=0)], dim=-1)))
            q, k, v = rearrange(mouse_qkv, "B L (K H D) -> K B L H D", K=3, H=self.heads_num)
            q, k = _apply_rope_after_memory(self.img_attn_q_norm(q).to(v), self.img_attn_k_norm(k).to(v), freqs_cis,
                                            mem_len)
            attn = rearrange(self.mouse_attn_layer(q, k, v), "(B S) T H D -> B (T S) (H D)", S=S)
            hidden_states = hidden_states + self.proj_mouse(attn)[0]

        if self.enable_keyboard:
            keyboard, mem_len = self._group_condition(keyboard_condition, keyboard_cond_memory, num_feats,
                                                      self.keyboard_embed)
            q = rearrange(self.mouse_attn_q(hidden_states)[0], "B L (H D) -> B L H D", H=self.heads_num)
            k, v = rearrange(self.keyboard_attn_kv(keyboard)[0], "B L (K H D) -> K B L H D", K=2, H=self.heads_num)
            q = rearrange(self.key_attn_q_norm(q).to(v), "B (T S) H D -> (B S) T H D", S=S)
            q, k = _apply_rope_after_memory(q, self.key_attn_k_norm(k).to(v), freqs_cis, mem_len)
            attn = self.keyboard_attn_layer(q, k.repeat_interleave(S, dim=0), v.repeat_interleave(S, dim=0))
            attn = rearrange(attn, "(B S) T H D -> B (T S) (H D)", S=S)
            hidden_states = hidden_states + self.proj_keyboard(attn)[0]
        return hidden_states
