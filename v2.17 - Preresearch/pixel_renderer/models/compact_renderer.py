"""Compact bit-exact v1.3.1 inference renderer."""

# This renderer keeps the v1.3.1 inference path in a single module.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .boundary_refinement import BoundaryAwareResidualHead
from .hierarchy import HierarchicalRenderer64
from .residual_heads import BoundedResidualHead, SparseCandidateGate


class CompactRenderer64(nn.Module):
    """Only the modules exercised by the promoted v1.3 inference path."""

    max_resolution = 64

    def __init__(
        self,
        hierarchy_config: Mapping[str, object],
        residual_hidden_channels: int = 96,
        residual_max_delta: float = 32.0,
        gate_projection_channels: int = 8,
        gate_hidden_channels: int = 32,
        base_gate_threshold: float = 0.0,
        base_noncircular_gate_threshold: float | None = 0.5,
        refinement_projection_channels: int = 16,
        refinement_hidden_channels: int = 64,
        refinement_max_delta: float = 16.0,
        refinement_gate_threshold: float = 0.7,
        refinement_noncircular_gate_threshold: float | None = 0.5,
    ) -> None:
        super().__init__()
        self.renderer64 = HierarchicalRenderer64.from_config(
            hierarchy_config
        )
        # The residual path takes over from the original pixel head.
        self.renderer64.pixel_head64 = nn.Identity()
        hidden_channels = int(
            hierarchy_config.get("hidden_channels64", 192)
        )
        # Predict the correction and its gate from the same hierarchy.
        self.hierarchical_residual = BoundedResidualHead(
            hidden_channels,
            residual_hidden_channels,
            residual_max_delta,
        )
        self.hierarchical_gate = SparseCandidateGate(
            hidden_channels,
            projection_channels=gate_projection_channels,
            gate_channels=gate_hidden_channels,
        )
        self.refinement = BoundaryAwareResidualHead(
            hidden_channels,
            projection_channels=refinement_projection_channels,
            refinement_channels=refinement_hidden_channels,
            max_delta=refinement_max_delta,
        )
        # Keep separate thresholds for the first edit and the boundary pass.
        self.residual_max_delta = float(residual_max_delta)
        self.base_gate_threshold = float(base_gate_threshold)
        self.base_noncircular_gate_threshold = (
            None
            if base_noncircular_gate_threshold is None
            else float(base_noncircular_gate_threshold)
        )
        self.refinement_gate_threshold = float(
            refinement_gate_threshold
        )
        self.refinement_noncircular_gate_threshold = (
            None
            if refinement_noncircular_gate_threshold is None
            else float(refinement_noncircular_gate_threshold)
        )

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> CompactRenderer64:
        hierarchy = config.get("hierarchy")
        if not isinstance(hierarchy, Mapping):
            raise TypeError(
                "hierarchical64_v131 config requires hierarchy"
            )
        return cls(
            hierarchy_config=hierarchy,
            residual_hidden_channels=int(
                config.get("residual_hidden_channels", 96)
            ),
            residual_max_delta=float(
                config.get("residual_max_delta", 32.0)
            ),
            gate_projection_channels=int(
                config.get("gate_projection_channels", 8)
            ),
            gate_hidden_channels=int(
                config.get("gate_hidden_channels", 32)
            ),
            base_gate_threshold=float(
                config.get("base_gate_threshold", 0.0)
            ),
            base_noncircular_gate_threshold=(
                None
                if config.get("base_noncircular_gate_threshold")
                is None
                else float(
                    config["base_noncircular_gate_threshold"]
                )
            ),
            refinement_projection_channels=int(
                config.get("refinement_projection_channels", 16)
            ),
            refinement_hidden_channels=int(
                config.get("refinement_hidden_channels", 64)
            ),
            refinement_max_delta=float(
                config.get("refinement_max_delta", 16.0)
            ),
            refinement_gate_threshold=float(
                config.get("refinement_gate_threshold", 0.7)
            ),
            refinement_noncircular_gate_threshold=(
                None
                if config.get(
                    "refinement_noncircular_gate_threshold"
                )
                is None
                else float(
                    config[
                        "refinement_noncircular_gate_threshold"
                    ]
                )
            ),
        )

    def _noncircular_route(
        self, reference: torch.Tensor
    ) -> torch.Tensor:
        renderer32 = self.renderer64.renderer32
        # Reuse the small renderer's silhouette check for both gates.
        if renderer32.noncircular_circle_template.numel() > 0:
            return renderer32._noncircular_route(reference)
        return torch.zeros(
            reference.shape[0],
            device=reference.device,
            dtype=torch.bool,
        )

    @staticmethod
    def _threshold(
        route: torch.Tensor,
        default: float,
        noncircular: float | None,
        dtype: torch.dtype,
    ) -> float | torch.Tensor:
        # Fall back to the standard threshold when there is no specialist setting.
        if noncircular is None:
            return default
        return torch.where(
            route,
            torch.full_like(route, noncircular, dtype=dtype),
            torch.full_like(route, default, dtype=dtype),
        ).reshape(-1, 1, 1)

    def forward(
        self,
        reference: torch.Tensor,
        *,
        condition32: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Extract the shared features once for both correction passes.
        features = self.renderer64.features64(
            reference, condition32=condition32
        )
        hidden = features["hidden64"]
        residual = self.hierarchical_residual(hidden)
        # The gate sees the proposed change before it is applied.
        residual_gate = self.hierarchical_gate(
            hidden,
            residual,
            features["guide_rgb"],
            features["alpha_coverage"],
            self.residual_max_delta,
        )
        residual_probability = (
            residual_gate.float().softmax(dim=1)[:, 1]
        )
        route = self._noncircular_route(reference)
        base_threshold = self._threshold(
            route,
            self.base_gate_threshold,
            self.base_noncircular_gate_threshold,
            residual_probability.dtype,
        )
        # Only the accepted part of the residual reaches the next stage.
        applied = residual * (
            residual_probability >= base_threshold
        )[:, None]
        # Clip the first pass before looking for boundary corrections.
        base_rgb = (
            features["guide_rgb"].float() + applied
        ).clamp(0.0, 255.0)
        refinement = self.refinement(
            hidden,
            base_rgb,
            applied,
            features["guide_rgb"],
            features["alpha_coverage"],
            self.residual_max_delta,
        )
        refinement_probability = (
            refinement["refinement_gate_logits"]
            .float()
            .softmax(dim=1)[:, 1]
        )
        # The edge pass has its own threshold, separate from the residual gate.
        refinement_threshold = self._threshold(
            route,
            self.refinement_gate_threshold,
            self.refinement_noncircular_gate_threshold,
            refinement_probability.dtype,
        )
        # The second gate decides which of the refined pixels survive.
        edit_mask = (
            refinement_probability >= refinement_threshold
        )
        selected_rgb = (
            base_rgb
            + refinement["refinement_delta"] * edit_mask[:, None]
        ).clamp(0.0, 255.0)
        return {
            **features,
            **refinement,
            "hierarchical_delta": residual,
            "hierarchical_gate_logits": residual_gate,
            "hierarchical_edit_probability": residual_probability,
            "hierarchical_applied_delta": applied,
            "sparse_hierarchical_rgb": base_rgb,
            "noncircular_route": route,
            "refinement_edit_probability": (
                refinement_probability
            ),
            "refinement_edit_mask": edit_mask,
            "selected_rgb": selected_rgb,
        }

    @staticmethod
    def _decode(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        # Use the same binary silhouette for every colour channel.
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.renderer64.renderer32.predict(reference)
        if resolution != 64:
            raise ValueError("v1.3.1 supports only 32px and 64px output")
        return self.decode64(self(reference))
