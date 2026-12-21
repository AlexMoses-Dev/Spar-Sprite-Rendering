"""v1.1 bounded 64px residual candidates and patch-level routing."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .hierarchy import HierarchicalRenderer64


class BoundedResidualHead(nn.Module):
    """Predict a small continuous RGB correction around a protected guide."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        max_delta: float,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(hidden_channels, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.max_delta = float(max_delta)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.output(self.body(hidden)).tanh() * self.max_delta


class PatchSelector64(nn.Module):
    """Route coherent 4x4 regions between guide/direct/hierarchical RGB."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 16,
        selector_channels: int = 64,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        if 64 % patch_size:
            raise ValueError("patch_size must divide 64")
        self.patch_size = int(patch_size)
        self.direct_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        self.hierarchical_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        feature_channels = projection_channels * 2 + 11
        self.body = nn.Sequential(
            nn.Conv2d(
                feature_channels,
                selector_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, selector_channels),
            nn.SiLU(),
            nn.Conv2d(
                selector_channels,
                selector_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, selector_channels),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(selector_channels, 3, 1)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([2.0, -2.0, -2.0]))

    @staticmethod
    def _guide_edge(guide: torch.Tensor) -> torch.Tensor:
        guide = guide.float() / 255.0
        horizontal = F.pad(
            (guide[:, :, :, 1:] - guide[:, :, :, :-1]).abs().mean(
                dim=1, keepdim=True
            ),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (guide[:, :, 1:, :] - guide[:, :, :-1, :]).abs().mean(
                dim=1, keepdim=True
            ),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self,
        direct_hidden: torch.Tensor,
        hierarchical_hidden: torch.Tensor,
        direct_delta: torch.Tensor,
        hierarchical_delta: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        max_delta: float,
    ) -> torch.Tensor:
        scale = max(1.0, float(max_delta))
        features = torch.cat(
            (
                self.direct_projection(direct_hidden),
                self.hierarchical_projection(hierarchical_hidden),
                direct_delta / scale,
                hierarchical_delta / scale,
                (direct_delta - hierarchical_delta).abs() / scale,
                alpha_coverage[:, None],
                self._guide_edge(guide_rgb),
            ),
            dim=1,
        )
        pooled = F.avg_pool2d(
            features,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        return self.output(self.body(pooled))


class ResidualSelectorRenderer64(nn.Module):
    """Frozen v1.0 plus direct/hierarchical bounded residual candidates."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        residual_hidden_channels: int = 96,
        selector_projection_channels: int = 16,
        selector_hidden_channels: int = 64,
        selector_patch_size: int = 4,
        max_rgb_delta: float = 32.0,
        selector_threshold: float = 0.5,
        selector_margin: float = 0.0,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = HierarchicalRenderer64.from_config(
            base_renderer_config
        )
        hidden_channels = int(
            base_renderer_config.get("hidden_channels64", 192)
        )
        self.direct_residual = BoundedResidualHead(
            hidden_channels, residual_hidden_channels, max_rgb_delta
        )
        self.hierarchical_residual = BoundedResidualHead(
            hidden_channels, residual_hidden_channels, max_rgb_delta
        )
        self.selector = PatchSelector64(
            hidden_channels,
            projection_channels=selector_projection_channels,
            selector_channels=selector_hidden_channels,
            patch_size=selector_patch_size,
        )
        self.max_rgb_delta = float(max_rgb_delta)
        self.selector_threshold = float(selector_threshold)
        self.selector_margin = float(selector_margin)
        self.freeze_base_renderer = bool(freeze_base_renderer)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> ResidualSelectorRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v11 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            residual_hidden_channels=int(
                config.get("residual_hidden_channels", 96)
            ),
            selector_projection_channels=int(
                config.get("selector_projection_channels", 16)
            ),
            selector_hidden_channels=int(
                config.get("selector_hidden_channels", 64)
            ),
            selector_patch_size=int(
                config.get("selector_patch_size", 4)
            ),
            max_rgb_delta=float(config.get("max_rgb_delta", 32.0)),
            selector_threshold=float(
                config.get("selector_threshold", 0.5)
            ),
            selector_margin=float(config.get("selector_margin", 0.0)),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> ResidualSelectorRenderer64:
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

    def _direct_hidden(
        self, base: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        zeros = torch.zeros_like(base["coarse64"])
        fused = self.base_renderer.fusion(
            torch.cat(
                (base["reference64"], zeros, base["guide64"]), dim=1
            )
        )
        return self.base_renderer.decoder64(
            fused + self.base_renderer.position64
        )

    def candidate_features(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            base = self.base_renderer.features64(reference)
            direct_hidden = self._direct_hidden(base)
        hierarchical_hidden = base["hidden64"]
        direct_delta = self.direct_residual(direct_hidden)
        hierarchical_delta = self.hierarchical_residual(
            hierarchical_hidden
        )
        guide = base["guide_rgb"].float()
        direct_rgb = (guide + direct_delta).clamp(0.0, 255.0)
        hierarchical_rgb = (
            guide + hierarchical_delta
        ).clamp(0.0, 255.0)
        return {
            "guide_rgb": base["guide_rgb"],
            "alpha_coverage": base["alpha_coverage"],
            "prediction32": base["prediction32"],
            "direct_delta": direct_delta,
            "hierarchical_delta": hierarchical_delta,
            "direct_rgb": direct_rgb,
            "hierarchical_rgb": hierarchical_rgb,
            "direct_hidden": direct_hidden,
            "hierarchical_hidden": hierarchical_hidden,
        }

    def hierarchical_candidate_features(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute only the candidate used by hierarchical-only inference."""
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            base = self.base_renderer.features64(reference)
        hierarchical_hidden = base["hidden64"]
        hierarchical_delta = self.hierarchical_residual(
            hierarchical_hidden
        )
        hierarchical_rgb = (
            base["guide_rgb"].float() + hierarchical_delta
        ).clamp(0.0, 255.0)
        return {
            "guide_rgb": base["guide_rgb"],
            "alpha_coverage": base["alpha_coverage"],
            "prediction32": base["prediction32"],
            "hierarchical_delta": hierarchical_delta,
            "hierarchical_rgb": hierarchical_rgb,
            "hierarchical_hidden": hierarchical_hidden,
        }

    def forward(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        outputs = self.candidate_features(reference)
        selector_patch = self.selector(
            outputs["direct_hidden"],
            outputs["hierarchical_hidden"],
            outputs["direct_delta"],
            outputs["hierarchical_delta"],
            outputs["guide_rgb"],
            outputs["alpha_coverage"],
            self.max_rgb_delta,
        )
        selector = F.interpolate(
            selector_patch,
            size=(64, 64),
            mode="nearest",
        )
        outputs["selector_logits_patch"] = selector_patch
        outputs["selector_logits"] = selector
        return outputs

    @staticmethod
    def _candidate_tensor(
        outputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        return torch.stack(
            (
                outputs["guide_rgb"].float(),
                outputs["direct_rgb"],
                outputs["hierarchical_rgb"],
            ),
            dim=1,
        ).round().clamp(0, 255).long()

    def decode64(
        self,
        outputs: Mapping[str, torch.Tensor],
        *,
        selector_threshold: float | None = None,
        selector_margin: float | None = None,
    ) -> torch.Tensor:
        probabilities = outputs["selector_logits"].float().softmax(dim=1)
        alternative_score, alternative_index = probabilities[:, 1:].max(
            dim=1
        )
        route = alternative_index + 1
        threshold = (
            self.selector_threshold
            if selector_threshold is None
            else float(selector_threshold)
        )
        margin = (
            self.selector_margin
            if selector_margin is None
            else float(selector_margin)
        )
        accept = (
            (alternative_score >= threshold)
            & (alternative_score - probabilities[:, 0] >= margin)
        )
        route = torch.where(accept, route, torch.zeros_like(route))
        candidates = self._candidate_tensor(outputs)
        index = route[:, None, None, :, :].expand(-1, 1, 3, -1, -1)
        rgb = candidates.gather(1, index).squeeze(1)
        alpha = (outputs["alpha_coverage"] >= 0.5).long()
        rgb = rgb * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def decode_candidate(
        self,
        outputs: Mapping[str, torch.Tensor],
        route: int,
    ) -> torch.Tensor:
        if route not in (0, 1, 2):
            raise ValueError("route must be 0, 1, or 2")
        rgb = self._candidate_tensor(outputs)[:, route]
        alpha = (outputs["alpha_coverage"] >= 0.5).long()
        rgb = rgb * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.base_renderer.predict(reference, resolution=32)
        if resolution != 64:
            raise ValueError("v1.1 supports only 32px and 64px output")
        return self.decode64(self(reference))
