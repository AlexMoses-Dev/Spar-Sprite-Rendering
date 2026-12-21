"""v1.3 boundary-aware refinement of the sparse hierarchical 64px path."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .regret_selector import RegretSelectorRenderer64
from .residual_selector import PatchSelector64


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
        self.local = self._branch(
            input_channels, refinement_channels, dilation=1
        )
        self.region = self._branch(
            input_channels, refinement_channels, dilation=2
        )
        self.context = self._branch(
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
    def _branch(
        input_channels: int,
        hidden_channels: int,
        *,
        dilation: int,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                input_channels,
                hidden_channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )

    @staticmethod
    def _alpha_edge(alpha: torch.Tensor) -> torch.Tensor:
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
        guide_edge = PatchSelector64._guide_edge(guide_rgb)
        alpha_edge = self._alpha_edge(alpha_coverage.float())
        boundary = torch.maximum(guide_edge, alpha_edge)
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


class BoundaryRefinementRenderer64(nn.Module):
    """Frozen v1.2.1 plus a guarded boundary-aware RGB refinement."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        projection_channels: int = 16,
        refinement_channels: int = 64,
        max_rgb_delta: float = 16.0,
        gate_threshold: float = 0.5,
        noncircular_gate_threshold: float | None = None,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = RegretSelectorRenderer64.from_config(
            base_renderer_config
        )
        v11 = base_renderer_config["base_renderer"]
        hierarchy = v11["base_renderer"]
        hidden_channels = int(
            hierarchy.get("hidden_channels64", 192)
        )
        self.refinement = BoundaryAwareResidualHead(
            hidden_channels,
            projection_channels=projection_channels,
            refinement_channels=refinement_channels,
            max_delta=max_rgb_delta,
        )
        self.gate_threshold = float(gate_threshold)
        self.noncircular_gate_threshold = (
            None
            if noncircular_gate_threshold is None
            else float(noncircular_gate_threshold)
        )
        self.freeze_base_renderer = bool(freeze_base_renderer)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> BoundaryRefinementRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v13 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            projection_channels=int(
                config.get("projection_channels", 16)
            ),
            refinement_channels=int(
                config.get("refinement_channels", 64)
            ),
            max_rgb_delta=float(config.get("max_rgb_delta", 16.0)),
            gate_threshold=float(config.get("gate_threshold", 0.5)),
            noncircular_gate_threshold=(
                None
                if config.get("noncircular_gate_threshold") is None
                else float(config["noncircular_gate_threshold"])
            ),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> BoundaryRefinementRenderer64:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        if self.freeze_base_renderer:
            self.base_renderer.eval()
        return self

    def load_base_state(
        self, state: Mapping[str, torch.Tensor]
    ) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        if self.freeze_base_renderer:
            self.freeze_base()

    def forward(
        self,
        reference: torch.Tensor,
        *,
        gate_threshold: float | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            base = self.base_renderer.hierarchical_sparse_features(
                reference
            )
        refinement = self.refinement(
            base["hierarchical_hidden"],
            base["sparse_hierarchical_rgb"],
            base["hierarchical_applied_delta"],
            base["guide_rgb"],
            base["alpha_coverage"],
            self.base_renderer.base_renderer.max_rgb_delta,
        )
        raw_rgb = (
            base["sparse_hierarchical_rgb"]
            + refinement["refinement_delta"]
        ).clamp(0.0, 255.0)
        probability = (
            refinement["refinement_gate_logits"]
            .float()
            .softmax(dim=1)[:, 1]
        )
        threshold: float | torch.Tensor
        if gate_threshold is None:
            threshold = self.gate_threshold
            if self.noncircular_gate_threshold is not None:
                route = base["noncircular_route"]
                threshold = torch.where(
                    route,
                    torch.full_like(
                        route,
                        self.noncircular_gate_threshold,
                        dtype=probability.dtype,
                    ),
                    torch.full_like(
                        route,
                        self.gate_threshold,
                        dtype=probability.dtype,
                    ),
                )
        else:
            threshold = gate_threshold
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(
                device=probability.device,
                dtype=probability.dtype,
            ).reshape(-1, 1, 1)
        edit_mask = probability >= threshold
        selected_rgb = (
            base["sparse_hierarchical_rgb"]
            + refinement["refinement_delta"] * edit_mask[:, None]
        ).clamp(0.0, 255.0)
        return {
            **base,
            **refinement,
            "raw_refined_rgb": raw_rgb,
            "refinement_edit_probability": probability,
            "refinement_edit_mask": edit_mask,
            "selected_rgb": selected_rgb,
        }

    @staticmethod
    def _decode_rgb(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    def decode_base(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["sparse_hierarchical_rgb"],
            outputs["alpha_coverage"],
        )

    def decode_raw(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["raw_refined_rgb"], outputs["alpha_coverage"]
        )

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.base_renderer.predict(
                reference, resolution=32
            )
        if resolution != 64:
            raise ValueError("v1.3 supports only 32px and 64px output")
        return self.decode64(self(reference))
