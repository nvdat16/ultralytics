# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Retinexformer low-light image enhancement model, used as a knowledge distillation teacher.

Port of https://github.com/caiyuanhao1998/Retinexformer (Cai et al., ICCV 2023). Module and parameter names match the
original so its BasicSR checkpoints (e.g. `LOL_v2_real.pth`) load with `strict=True`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PreNorm(nn.Module):
    """Apply LayerNorm over the channel-last input before the wrapped module."""

    def __init__(self, dim: int, fn: nn.Module):
        """Initialize with the normalized dimension and the wrapped module."""
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x and apply the wrapped module."""
        return self.fn(self.norm(x))


class Illumination_Estimator(nn.Module):
    """Estimate the illumination map and illumination features of a low-light image."""

    def __init__(self, n_fea_middle: int, n_fea_in: int = 4, n_fea_out: int = 3):
        """Initialize with the feature width, input channels (image + mean channel) and output channels."""
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=n_fea_in)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return illumination features (B, C, H, W) and the illumination map (B, 3, H, W)."""
        illu_fea = self.depth_conv(self.conv1(torch.cat([img, img.mean(dim=1, keepdim=True)], dim=1)))
        return illu_fea, self.conv2(illu_fea)


class IG_MSA(nn.Module):
    """Illumination-guided multi-head self-attention across channels."""

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8):
        """Initialize with the channel dimension, head width and number of heads."""
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def forward(self, x_in: torch.Tensor, illu_fea_trans: torch.Tensor) -> torch.Tensor:
        """Attend over channel-last features (B, H, W, C) guided by illumination features of the same shape."""
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)
        v_inp = self.to_v(x)
        q, k, v, illu_attn = (
            t.reshape(b, h * w, self.num_heads, -1).transpose(1, 2)
            for t in (self.to_q(x), self.to_k(x), v_inp, illu_fea_trans.flatten(1, 2))
        )
        v = (v * illu_attn).transpose(-2, -1)
        q = F.normalize(q.transpose(-2, -1), dim=-1, p=2)
        k = F.normalize(k.transpose(-2, -1), dim=-1, p=2)
        attn = ((k @ q.transpose(-2, -1)) * self.rescale).softmax(dim=-1)
        x = (attn @ v).permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.proj(x).view(b, h, w, c) + out_p


class FeedForward(nn.Module):
    """Depthwise-convolution feed-forward network on channel-last features."""

    def __init__(self, dim: int, mult: int = 4):
        """Initialize with the channel dimension and hidden expansion ratio."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            nn.GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the network to channel-last features (B, H, W, C)."""
        return self.net(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)


class IGAB(nn.Module):
    """Illumination-guided attention block."""

    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8, num_blocks: int = 2):
        """Initialize with the channel dimension, head width, number of heads and number of attention blocks."""
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.ModuleList([IG_MSA(dim=dim, dim_head=dim_head, heads=heads), PreNorm(dim, FeedForward(dim=dim))])
            for _ in range(num_blocks)
        )

    def forward(self, x: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        """Refine features (B, C, H, W) guided by illumination features of the same shape."""
        x = x.permute(0, 2, 3, 1)
        illu_fea_trans = illu_fea.permute(0, 2, 3, 1)
        for attn, ff in self.blocks:
            x = attn(x, illu_fea_trans=illu_fea_trans) + x
            x = ff(x) + x
        return x.permute(0, 3, 1, 2)


class Denoiser(nn.Module):
    """U-shaped corruption restorer guided by illumination features."""

    def __init__(self, in_dim: int = 3, out_dim: int = 3, dim: int = 31, level: int = 2, num_blocks=(2, 4, 4)):
        """Initialize with image channels, base width, number of down/up-sampling levels and blocks per level.

        Args:
            in_dim (int): Input image channels.
            out_dim (int): Output image channels.
            dim (int): Base feature width, doubled at each level.
            level (int): Number of encoder/decoder levels; input sides must be divisible by 2**level.
            num_blocks (tuple[int, ...]): Attention blocks per encoder level followed by the bottleneck.
        """
        super().__init__()
        self.dim = dim
        self.level = level
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        self.encoder_layers = nn.ModuleList()
        dim_level = dim
        for i in range(level):
            self.encoder_layers.append(
                nn.ModuleList(
                    [
                        IGAB(dim=dim_level, num_blocks=num_blocks[i], dim_head=dim, heads=dim_level // dim),
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),  # feature downsample
                        nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),  # illumination downsample
                    ]
                )
            )
            dim_level *= 2

        self.bottleneck = IGAB(dim=dim_level, dim_head=dim, heads=dim_level // dim, num_blocks=num_blocks[-1])

        self.decoder_layers = nn.ModuleList()
        for i in range(level):
            self.decoder_layers.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose2d(dim_level, dim_level // 2, stride=2, kernel_size=2, padding=0),
                        nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                        IGAB(
                            dim=dim_level // 2,
                            num_blocks=num_blocks[level - 1 - i],
                            dim_head=dim,
                            heads=(dim_level // 2) // dim,
                        ),
                    ]
                )
            )
            dim_level //= 2

        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """Initialize Linear layers with truncated normal weights and LayerNorm layers to identity."""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor, illu_fea: torch.Tensor) -> torch.Tensor:
        """Restore the lit-up image x (B, C, H, W) guided by illumination features."""
        fea = self.embedding(x)
        fea_encoder, illu_fea_list = [], []
        for igab, fea_downsample, illu_fea_downsample in self.encoder_layers:
            fea = igab(fea, illu_fea)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)
            fea = fea_downsample(fea)
            illu_fea = illu_fea_downsample(illu_fea)

        fea = self.bottleneck(fea, illu_fea)

        for i, (fea_upsample, fusion, igab) in enumerate(self.decoder_layers):
            fea = fusion(torch.cat([fea_upsample(fea), fea_encoder[self.level - 1 - i]], dim=1))
            fea = igab(fea, illu_fea_list[self.level - 1 - i])
        return self.mapping(fea) + x


class RetinexFormer_Single_Stage(nn.Module):
    """One Retinexformer stage: illumination estimation, light-up and restoration."""

    def __init__(
        self, in_channels: int = 3, out_channels: int = 3, n_feat: int = 31, level: int = 2, num_blocks=(1, 1, 1)
    ):
        """Initialize with image channels, base width, number of levels and blocks per level."""
        super().__init__()
        self.estimator = Illumination_Estimator(n_feat)
        self.denoiser = Denoiser(
            in_dim=in_channels, out_dim=out_channels, dim=n_feat, level=level, num_blocks=num_blocks
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Enhance an image (B, 3, H, W) in [0, 1]."""
        illu_fea, illu_map = self.estimator(img)
        return self.denoiser(img * illu_map + img, illu_fea)


class RetinexFormer(nn.Module):
    """Retinexformer low-light image enhancement model.

    Examples:
        >>> model = RetinexFormer(n_feat=40, stage=1, num_blocks=(1, 2, 2))  # LOL-v2-real configuration
        >>> out = model(torch.rand(1, 3, 64, 64))
    """

    def __init__(
        self, in_channels: int = 3, out_channels: int = 3, n_feat: int = 31, stage: int = 3, num_blocks=(1, 1, 1)
    ):
        """Initialize Retinexformer.

        Args:
            in_channels (int): Input image channels.
            out_channels (int): Output image channels.
            n_feat (int): Base feature width.
            stage (int): Number of cascaded stages.
            num_blocks (tuple[int, ...]): Attention blocks per encoder level followed by the bottleneck.
        """
        super().__init__()
        self.stage = stage
        self.body = nn.Sequential(
            *[
                RetinexFormer_Single_Stage(in_channels, out_channels, n_feat, level=2, num_blocks=num_blocks)
                for _ in range(stage)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance an image (B, 3, H, W) in [0, 1]; H and W must be divisible by 4."""
        return self.body(x)
