"""Scale-specific projections from encoder channels into generator channels."""

# Each projection adapts one encoder scale for the matching generator scale.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


class FeaturePyramid(nn.Module):
    def __init__(self, input_channels: Mapping[str, int], output_channels: int) -> None:
        super().__init__()
        # Keep one projection per scale so the encoder widths can differ.
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(channels, output_channels, 1),
                    nn.GroupNorm(1, output_channels),
                    nn.SiLU(),
                )
                for name, channels in input_channels.items()
            }
        )

    def forward(self, details: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Match the decoder's feature names and skip unused encoder scales.
        return {
            name.replace("d", "f"): self.projections[name](features)
            for name, features in details.items()
            if name in self.projections
        }
