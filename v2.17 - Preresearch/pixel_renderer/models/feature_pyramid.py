"""Scale-specific projections from encoder channels into generator channels."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


class FeaturePyramid(nn.Module):
    def __init__(self, input_channels: Mapping[str, int], output_channels: int) -> None:
        super().__init__()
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
        return {
            name.replace("d", "f"): self.projections[name](features)
            for name, features in details.items()
            if name in self.projections
        }

