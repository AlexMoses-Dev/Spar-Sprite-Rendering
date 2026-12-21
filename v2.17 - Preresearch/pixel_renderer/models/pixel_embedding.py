"""Exact RGBA embeddings for hierarchical pixel conditioning."""

# Integer RGBA values become learned features for the next stage.

from __future__ import annotations

import torch
from torch import nn


class PixelEmbedding(nn.Module):
    """Embed categorical RGBA pixels into a spatial feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.red = nn.Embedding(256, channels)
        self.green = nn.Embedding(256, channels)
        self.blue = nn.Embedding(256, channels)
        # Binary opacity needs only two entries in its lookup table.
        self.alpha = nn.Embedding(2, channels)
        self.normalization = nn.GroupNorm(1, channels)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 4 or pixels.shape[1] != 4:
            raise ValueError("pixels must have shape [B,4,H,W]")
        # Sum the four lookups so each pixel has one fixed-width embedding.
        embedded = (
            self.red(pixels[:, 0].long())
            + self.green(pixels[:, 1].long())
            + self.blue(pixels[:, 2].long())
            + self.alpha(pixels[:, 3].long())
        )
        # Move the embedding dimension into the channel position for convolutions.
        return self.normalization(embedded.permute(0, 3, 1, 2).contiguous())
