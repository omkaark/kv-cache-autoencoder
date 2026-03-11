from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.data import CacheLayout


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
        nn.GELU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
        nn.GELU(),
    )


class Encoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            conv_block(in_channels, hidden),
            conv_block(hidden, hidden),
            nn.ConvTranspose2d(hidden, hidden, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, hidden), num_channels=hidden),
            nn.GELU(),
            conv_block(hidden, hidden),
            nn.Conv2d(hidden, 3, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_channels: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, hidden), num_channels=hidden),
            nn.GELU(),
            conv_block(hidden, hidden),
            nn.Conv2d(hidden, hidden, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, hidden), num_channels=hidden),
            nn.GELU(),
            conv_block(hidden, hidden),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class KvCacheAutoencoder(nn.Module):
    def __init__(self, layout: CacheLayout, hidden_channels: int) -> None:
        super().__init__()
        if layout.seq_len != 64 or layout.head_dim != 64:
            raise ValueError("This architecture requires seq_len=64 and head_dim=64.")
        self.layout = layout
        self.input_norm = nn.GroupNorm(
            num_groups=layout.channels,
            num_channels=layout.channels,
            affine=True,
        )
        self.encoder = Encoder(in_channels=layout.channels, hidden=hidden_channels)
        self.decoder = Decoder(out_channels=layout.channels, hidden=hidden_channels)

    def normalize(self, cache: torch.Tensor) -> torch.Tensor:
        return self.input_norm(cache)

    def encode(self, cache_norm: torch.Tensor) -> torch.Tensor:
        if self.training:
            return checkpoint(self.encoder, cache_norm, use_reentrant=False)
        return self.encoder(cache_norm)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.training:
            return checkpoint(self.decoder, z, use_reentrant=False)
        return self.decoder(z)

    def forward(self, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_norm = self.normalize(cache)
        latent = self.encode(cache_norm)
        recon_norm = self.decode(latent)
        return recon_norm, cache_norm, latent
