"""Learned cross-resolution conditioning adapters."""

# The 64 px stage receives a learned projection of the smaller sprite.

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .pixel_embedding import PixelEmbedding


class CoarseAdapter32To64(nn.Module):
    """Turn native 32px pixels into movable 64px structural features."""

    def __init__(
        self,
        hidden_channels: int,
        embedding_channels: int = 64,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        # Embed the exact channel values before mixing neighbouring pixels.
        self.embedding = PixelEmbedding(embedding_channels)
        self.input_projection = nn.Conv2d(
            embedding_channels, hidden_channels, 1
        )
        # Refine the enlarged features on the destination grid.
        self.refinement = nn.Sequential(
            *[
                ResidualBlock(hidden_channels, hidden_channels)
                for _ in range(blocks)
            ]
        )

    def forward(self, pixels32: torch.Tensor) -> torch.Tensor:
        features = self.input_projection(self.embedding(pixels32))
        # Resize the learned features so the larger grid can use them directly.
        features = F.interpolate(
            features,
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )
        return self.refinement(features)
