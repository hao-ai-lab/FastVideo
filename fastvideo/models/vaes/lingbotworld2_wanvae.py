import logging
from types import SimpleNamespace

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

__all__ = [
    'Wan2_1_VAE',
    'LingBotWorld2WanVAE',
]

CACHE_T = 2

LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922,
    -0.9497, 0.2503, -0.2921
]
LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
    2.8251, 1.9160
]


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad_t, pad_h, pad_w = self.padding
        self._padding = (pad_w, pad_w, pad_h, pad_h, 2 * pad_t, 0)
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and padding[4] > 0:
            x = torch.cat([cache_x.to(x.device), x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        return super().forward(x)


def _cached_conv(conv, x, feat_cache, feat_idx):
    """Run `conv` on a chunk behind the last frames of the previous chunk, then cache this chunk's last frames."""
    if feat_cache is None:
        return conv(x)
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        # cache last frame of last two chunk
        cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
    x = conv(x, feat_cache[idx])
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


def _run_layers(layers, x, feat_cache, feat_idx):
    for layer in layers:
        if isinstance(layer, CausalConv3d):
            x = _cached_conv(layer, x, feat_cache, feat_idx)
        elif isinstance(layer, ResidualBlock):
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)
    return x


class RMS_norm(nn.Module):

    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        shape = (dim, *((1, 1) if images else (1, 1, 1))) if channel_first else (dim, )
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):

    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):

    def __init__(self, dim, mode):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d', 'downsample3d')
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode in ('upsample2d', 'upsample3d'):
            self.resample = nn.Sequential(Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
                                          nn.Conv2d(dim, dim // 2, 3, padding=1))
        elif mode in ('downsample2d', 'downsample3d'):
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        else:
            self.resample = nn.Identity()
        if mode == 'upsample3d':
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == 'downsample3d':
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == 'upsample3d' and feat_cache is not None:
            idx = feat_idx[0]
            prev = feat_cache[idx]
            if prev is None:
                feat_cache[idx] = 'Rep'
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                is_rep = isinstance(prev, str)
                if cache_x.shape[2] < 2:
                    # cache last frame of last two chunk
                    head = torch.zeros_like(cache_x) if is_rep else prev[:, :, -1:, :, :].to(cache_x.device)
                    cache_x = torch.cat([head, cache_x], dim=2)
                x = self.time_conv(x) if is_rep else self.time_conv(x, prev)
                feat_cache[idx] = cache_x
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
            feat_idx[0] += 1

        t = x.shape[2]
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.resample(x)
        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)

        if self.mode == 'downsample3d' and feat_cache is not None:
            idx = feat_idx[0]
            prev = feat_cache[idx]
            cache_x = x.clone() if prev is None else x[:, :, -1:, :, :].clone()
            if prev is not None:
                x = self.time_conv(torch.cat([prev[:, :, -1:, :, :], x], 2))
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        return x

    def init_weight(self, conv):
        """Make the middle frame of the temporal kernel an identity."""
        nn.init.zeros_(conv.weight)
        conv.weight.data[:, :, 1, 0, 0] = torch.eye(*conv.weight.shape[:2])
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv):
        """Make both halves of the output channels copy the current frame."""
        nn.init.zeros_(conv.weight)
        half, in_dim = conv.weight.shape[0] // 2, conv.weight.shape[1]
        conv.weight.data[:half, :, -1, 0, 0] = conv.weight.data[half:, :, -1, 0, 0] = torch.eye(half, in_dim)
        nn.init.zeros_(conv.bias.data)


class ResidualBlock(nn.Module):

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(RMS_norm(in_dim, images=False), nn.SiLU(),
                                      CausalConv3d(in_dim, out_dim, 3, padding=1), RMS_norm(out_dim, images=False),
                                      nn.SiLU(), nn.Dropout(dropout), CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) \
            if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        # Order matters for exact results: the sum takes the memory layout of its first operand (which decides how later
        # reductions round), and autograd accumulates in execution order.
        h = self.shortcut(x)
        return _run_layers(self.residual, x, feat_cache, feat_idx) + h


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = self.norm(rearrange(x, 'b c t h w -> (b t) c h w'))
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = self.proj(x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w))
        return rearrange(x, '(b t) c h w-> b c t h w', t=t) + identity


class Encoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temperal_downsample[i] else 'downsample2d'
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim),
                                    ResidualBlock(out_dim, out_dim, dropout))

        # output blocks
        self.head = nn.Sequential(RMS_norm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, z_dim, 3,
                                                                                           padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)
        x = _run_layers(self.middle, x, feat_cache, feat_idx)
        return _run_layers(self.head, x, feat_cache, feat_idx)


class Decoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_upsample=[False, True, True],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2**(len(dim_mult) - 2)

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]),
                                    ResidualBlock(dims[0], dims[0], dropout))

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # upsample block
            if i != len(dim_mult) - 1:
                mode = 'upsample3d' if temperal_upsample[i] else 'upsample2d'
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks
        self.head = nn.Sequential(RMS_norm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, 3, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x = _cached_conv(self.conv1, x, feat_cache, feat_idx)
        x = _run_layers(self.middle, x, feat_cache, feat_idx)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)
        return _run_layers(self.head, x, feat_cache, feat_idx)


def count_conv3d(model):
    return sum(isinstance(m, CausalConv3d) for m in model.modules())


class WanVAE_(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        # modules
        self.encoder = Encoder3d(dim, z_dim * 2, dim_mult, num_res_blocks, attn_scales, self.temperal_downsample,
                                 dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, dim_mult, num_res_blocks, attn_scales, self.temperal_upsample, dropout)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var

    def encode(self, x, scale):
        self.clear_cache()
        out = []
        for i in range(1 + (x.shape[2] - 1) // 4):
            self._enc_conv_idx = [0]
            chunk = x[:, :, :1, :, :] if i == 0 else x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :]
            out.append(self.encoder(chunk, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx))
        mu, log_var = self.conv1(torch.cat(out, 2)).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        return mu

    def decode(self, z, scale):
        self.clear_cache()
        # z: [b,c,t,h,w]
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        x = self.conv2(z)
        out = []
        for i in range(z.shape[2]):
            self._conv_idx = [0]
            out.append(self.decoder(x[:, :, i:i + 1, :, :], feat_cache=self._feat_map, feat_idx=self._conv_idx))
        self.clear_cache()
        return torch.cat(out, 2)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def sample(self, imgs, deterministic=False):
        mu, log_var = self.encode(imgs)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        return mu + std * torch.randn_like(std)

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        #cache encode
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num


def _video_vae(pretrained_path=None, z_dim=None, device='cpu', **kwargs):
    """
    Autoencoder3d adapted from Stable Diffusion 1.x, 2.x and XL.
    """
    # params
    cfg = dict(dim=96,
               z_dim=z_dim,
               dim_mult=[1, 2, 4, 4],
               num_res_blocks=2,
               attn_scales=[],
               temperal_downsample=[False, True, True],
               dropout=0.0)
    cfg.update(**kwargs)

    # init model
    with torch.device('meta'):
        model = WanVAE_(**cfg)

    # load checkpoint
    logging.info(f'loading {pretrained_path}')
    model.load_state_dict(torch.load(pretrained_path, map_location=device), assign=True)

    return model


class Wan2_1_VAE:

    def __init__(self, z_dim=16, vae_pth='cache/vae_step_411000.pth', dtype=torch.float, device="cuda"):
        self.dtype = dtype
        self.device = device

        self.mean = torch.tensor(LATENTS_MEAN, dtype=dtype, device=device)
        self.std = torch.tensor(LATENTS_STD, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
        ).eval().requires_grad_(False).to(device)

    def encode(self, videos):
        """
        videos: A list of videos each with shape [C, T, H, W].
        """
        with amp.autocast(dtype=self.dtype):
            return [self.model.encode(u.unsqueeze(0), self.scale).float().squeeze(0) for u in videos]

    def decode(self, zs):
        with amp.autocast(dtype=self.dtype):
            return [self.model.decode(u.unsqueeze(0), self.scale).float().clamp_(-1, 1).squeeze(0) for u in zs]


class LingBotWorld2WanVAE(nn.Module):
    """FastVideo-facing wrapper around the exact LingBot World 2 Wan2.1 VAE computation."""

    handles_latent_denorm = True

    def __init__(self, config, checkpoint_path=None, dtype=torch.float):
        """Load the official LingBot World 2 VAE weights and expose FastVideo VAE APIs."""
        super().__init__()
        self.config = config
        self.dtype = dtype
        z_dim = int(getattr(config, "z_dim", 16))
        mean = torch.tensor(getattr(config, "latents_mean"), dtype=dtype)
        std = torch.tensor(getattr(config, "latents_std"), dtype=dtype)
        self.register_buffer("shift_factor", mean.view(1, z_dim, 1, 1, 1), persistent=False)
        self.register_buffer("scaling_factor", (1.0 / std).view(1, z_dim, 1, 1, 1), persistent=False)
        self.scale = [mean, 1.0 / std]

        if checkpoint_path is None:
            self.model = WanVAE_(dim=96,
                                 z_dim=z_dim,
                                 dim_mult=[1, 2, 4, 4],
                                 num_res_blocks=2,
                                 attn_scales=[],
                                 temperal_downsample=[False, True, True],
                                 dropout=0.0)
        else:
            self.model = _video_vae(pretrained_path=checkpoint_path, z_dim=z_dim)
        self.model.eval().requires_grad_(False)

    def _scale_for(self, device: torch.device) -> list[torch.Tensor]:
        """Return source VAE scale tensors on the active device."""
        return [u.to(device) for u in self.scale]

    def encode(self, videos: torch.Tensor):
        """Encode `[B,C,T,H,W]` videos and return a FastVideo-style mean tensor."""
        if videos.ndim != 5:
            raise ValueError(f"LingBotWorld2WanVAE.encode expects 5D input, got {videos.shape}")
        scale = self._scale_for(videos.device)
        with amp.autocast(dtype=self.dtype):
            latents = [self.model.encode(video.unsqueeze(0), scale).float().squeeze(0) for video in videos]
        return SimpleNamespace(mean=torch.stack(latents, dim=0))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized LingBot World 2 latents to clamped `[-1,1]` video tensors."""
        if latents.ndim != 5:
            raise ValueError(f"LingBotWorld2WanVAE.decode expects 5D input, got {latents.shape}")
        scale = self._scale_for(latents.device)
        with amp.autocast(dtype=self.dtype):
            videos = [self.model.decode(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0) for u in latents]
        return torch.stack(videos, dim=0)


EntryClass = LingBotWorld2WanVAE
