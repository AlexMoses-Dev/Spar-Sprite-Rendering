"""Bounded RGB corrections and their pixel-level gate."""

import torch
from torch import nn

from .spatial import colour_edges


class BoundedResidualHead(nn.Module):
    """Predict a small continuous RGB correction around a protected guide."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        max_delta: float,
    ) -> None:
        super().__init__()
        # Keep both convolutions on the same grid as the source pixels.
        self.body = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )
        # Project the hidden features to one signed change per colour channel.
        self.output = nn.Conv2d(hidden_channels, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        # The final tanh bounds the edit before it reaches the renderer.
        self.max_delta = float(max_delta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(self.body(hidden)).tanh() * self.max_delta


class SparseCandidateGate(nn.Module):
    """Decide whether a candidate residual should alter each pixel."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 8,
        gate_channels: int = 32,
    ) -> None:
        super().__init__()
        # Compress the hidden state before adding the evidence for an edit.
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        self.body = nn.Sequential(
            nn.Conv2d(
                projection_channels + 6,
                gate_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, gate_channels),
            nn.SiLU(),
            nn.Conv2d(gate_channels, gate_channels, 3, padding=1),
            nn.GroupNorm(1, gate_channels),
            nn.SiLU(),
        )
        # The two logits represent keeping the guide or accepting the change.
        self.output = nn.Conv2d(gate_channels, 2, 1)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([2.0, -2.0]))

    def forward(
        self,
        hidden: torch.Tensor,
        delta: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        max_delta: float,
    ) -> torch.Tensor:
        # Normalize the proposed edit by its allowed range.
        scale = max(1.0, float(max_delta))
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                delta / scale,
                delta.abs().mean(dim=1, keepdim=True) / scale,
                colour_edges(guide_rgb)[:, None],
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        return self.output(self.body(features))
