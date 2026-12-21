"""v1.3 boundary-aware refinement of the sparse hierarchical 64px path."""

# The residual head gets boundary cues so it can treat edges separately.

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .spatial import colour_edges, residual_branch


class BoundaryAwareResidualHead(nn.Module):
    """Predict separate flat-region and boundary RGB corrections."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 16,
        refinement_channels: int = 64,
        max_delta: float = 16.0,
    ) -> None:
        super().__init__()
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        input_channels = projection_channels + 9
        # The three branches cover progressively wider neighbourhoods.
        self.local = residual_branch(
            input_channels, refinement_channels, dilation=1
        )
        self.region = residual_branch(
            input_channels, refinement_channels, dilation=2
        )
        self.context = residual_branch(
            input_channels, refinement_channels, dilation=4
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(
                refinement_channels * 3,
                refinement_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, refinement_channels),
            nn.SiLU(),
        )
        # Predict separate colour changes for interiors and edges.
        self.region_output = nn.Conv2d(refinement_channels, 3, 1)
        self.boundary_output = nn.Conv2d(refinement_channels, 3, 1)
        self.gate_output = nn.Conv2d(refinement_channels, 2, 1)
        nn.init.zeros_(self.region_output.weight)
        nn.init.zeros_(self.region_output.bias)
        nn.init.zeros_(self.boundary_output.weight)
        nn.init.zeros_(self.boundary_output.bias)
        nn.init.zeros_(self.gate_output.weight)
        with torch.no_grad():
            self.gate_output.bias.copy_(torch.tensor([2.0, -2.0]))
        self.max_delta = float(max_delta)

    @staticmethod
    def _alpha_edge(alpha: torch.Tensor) -> torch.Tensor:
        # Pad on the left and top to keep the edge map aligned with the mask.
        horizontal = F.pad(
            (alpha[:, :, 1:] - alpha[:, :, :-1]).abs(),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (alpha[:, 1:, :] - alpha[:, :-1, :]).abs(),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)[:, None]

    def forward(
        self,
        hidden: torch.Tensor,
        base_rgb: torch.Tensor,
        applied_delta: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        base_max_delta: float,
    ) -> dict[str, torch.Tensor]:
        guide_edge = colour_edges(guide_rgb)[:, None]
        alpha_edge = self._alpha_edge(alpha_coverage.float())
        # Either the guide or the silhouette can mark an edge.
        boundary = torch.maximum(guide_edge, alpha_edge)
        # Widen the edge region so the correction reaches adjacent pixels.
        boundary = F.max_pool2d(boundary, 3, 1, 1).clamp(0.0, 1.0)
        scale = max(1.0, float(base_max_delta))
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                base_rgb.float() / 127.5 - 1.0,
                applied_delta / scale,
                guide_edge,
                alpha_edge,
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        # Fuse the three views before choosing the size of the edit.
        fused = self.fusion(
            torch.cat(
                (
                    self.local(features),
                    self.region(features),
                    self.context(features),
                ),
                dim=1,
            )
        )
        # Let flat regions and boundaries learn different corrections.
        region_delta = self.region_output(fused)
        boundary_delta = self.boundary_output(fused)
        delta = (
            region_delta + boundary * boundary_delta
        ).tanh() * self.max_delta
        return {
            "refinement_delta": delta,
            "region_delta": region_delta,
            "boundary_delta": boundary_delta,
            "boundary_support": boundary[:, 0],
            "refinement_gate_logits": self.gate_output(fused),
        }
