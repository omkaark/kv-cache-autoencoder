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


def dilated_block(ch: int, dilation: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(num_groups=min(32, ch), num_channels=ch),
        nn.GELU(),
    )


def pack_to_layer_spatial(x: torch.Tensor) -> torch.Tensor:
    """
    [B, 96, 64, 64] → [B, 24, 128, 128]

    Each of the 24 layers becomes one channel. The 4 sub-tensors
    per layer are tiled as a 2×2 spatial grid:

        cols  0:64    64:128
        rows  0:64   K_head0   K_head1
        rows 64:128  V_head0   V_head1

    Token positions run along rows, head_dim along columns.
    K and V for the same token are now 64 rows apart — within
    the receptive field of the dilated encoder tower.
    """
    B = x.shape[0]
    x = x.reshape(B, 24, 4, 64, 64)
    K_h0, K_h1, V_h0, V_h1 = x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3]
    top = torch.cat([K_h0, K_h1], dim=3)   # [B, 24, 64, 128]
    bot = torch.cat([V_h0, V_h1], dim=3)   # [B, 24, 64, 128]
    return torch.cat([top, bot], dim=2)     # [B, 24, 128, 128]


def unpack_from_layer_spatial(x: torch.Tensor) -> torch.Tensor:
    """
    [B, 24, 128, 128] → [B, 96, 64, 64]  (inverse of pack_to_layer_spatial)
    """
    B = x.shape[0]
    K_h0 = x[:, :, :64, :64]
    K_h1 = x[:, :, :64, 64:]
    V_h0 = x[:, :, 64:, :64]
    V_h1 = x[:, :, 64:, 64:]
    packed = torch.stack([K_h0, K_h1, V_h0, V_h1], dim=2)  # [B, 24, 4, 64, 64]
    return packed.reshape(B, 96, 64, 64)


class Encoder(nn.Module):
    """
    [B, 24, 128, 128] → [B, 3, 128, 128]

    Dilated tower gives receptive field of 127 pixels, enough to span
    the full 128-row token axis so K and V for the same token interact.
    Receptive field: 1 + 2*(1+2+4+8+16+32) = 127
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.input_proj = conv_block(24, hidden)
        self.dilated = nn.Sequential(
            dilated_block(hidden, 1),
            dilated_block(hidden, 2),
            dilated_block(hidden, 4),
            dilated_block(hidden, 8),
            dilated_block(hidden, 16),
            dilated_block(hidden, 32),
        )
        self.output_proj = nn.Conv2d(hidden, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.dilated(x)
        return self.output_proj(x)


class Decoder(nn.Module):
    """
    [B, 3, 128, 128] → [B, 24, 128, 128]

    Intentionally shallower than encoder to force the bottleneck
    to carry real information rather than enabling reconstruction
    from a near-constant latent.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, hidden), num_channels=hidden),
            nn.GELU(),
            conv_block(hidden, hidden),
            conv_block(hidden, hidden),
            nn.Conv2d(hidden, 24, kernel_size=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class KvCacheAutoencoder(nn.Module):
    """
    Input:      [B, 96, 64, 64]    raw KV cache (float32)
    Reshape:    [B, 24, 128, 128]  one channel per layer, 2×2 K/V/head tile
    Bottleneck: [B,  3, 128, 128]  8× compression
    Output:     [B, 96, 64, 64]    reconstruction in normalized space

    Normalization: GroupNorm(groups=96) — per-channel per-sample.
    Handles attention sink outliers without cross-channel bleed.
    Batch invariant: identical at train and inference time.

    MSE loss is computed in normalized space on [B, 96, 64, 64] tensors.
    No denormalization needed unless doing functional KV evaluation.
    """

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
        self.encoder = Encoder(hidden=hidden_channels)
        self.decoder = Decoder(hidden=hidden_channels)

    def normalize(self, cache: torch.Tensor) -> torch.Tensor:
        """Raw [B, 96, 64, 64] → normalized. Used as the MSE target."""
        return self.input_norm(cache)

    def encode(self, cache_norm: torch.Tensor) -> torch.Tensor:
        """[B, 96, 64, 64] → [B, 3, 128, 128]"""
        x = pack_to_layer_spatial(cache_norm)
        if self.training:
            return checkpoint(self.encoder, x, use_reentrant=False)
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[B, 3, 128, 128] → [B, 96, 64, 64]"""
        if self.training:
            x = checkpoint(self.decoder, z, use_reentrant=False)
        else:
            x = self.decoder(z)
        return unpack_from_layer_spatial(x)

    def forward(self, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            recon_norm  [B, 96, 64, 64]   reconstruction in normalized space
            cache_norm  [B, 96, 64, 64]   normalized target for MSE loss
            latent      [B,  3, 128, 128] bottleneck visualization tensor
        """
        cache_norm = self.normalize(cache)
        latent = self.encode(cache_norm)
        recon_norm = self.decode(latent)
        return recon_norm, cache_norm, latent