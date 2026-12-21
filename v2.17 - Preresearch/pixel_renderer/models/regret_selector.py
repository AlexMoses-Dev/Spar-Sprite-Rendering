"""v1.2 sparse residual application and multi-scale regret routing."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .residual_selector import (
    PatchSelector64,
    ResidualSelectorRenderer64,
)


class SparseCandidateGate(nn.Module):
    """Decide whether a candidate residual should alter each pixel."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 8,
        gate_channels: int = 32,
    ) -> None:
        super().__init__()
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
        scale = max(1.0, float(max_delta))
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                delta / scale,
                delta.abs().mean(dim=1, keepdim=True) / scale,
                PatchSelector64._guide_edge(guide_rgb),
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        return self.output(self.body(features))


class MultiScaleRegretSelector(nn.Module):
    """Predict candidate error using aligned 4x4 and 8x8 context."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 12,
        selector_channels: int = 64,
        error_scale: float = 32.0,
    ) -> None:
        super().__init__()
        self.direct_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        self.hierarchical_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        feature_channels = projection_channels * 2 + 13
        self.local = self._branch(feature_channels, selector_channels)
        self.context = self._branch(feature_channels, selector_channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(
                selector_channels * 2,
                selector_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, selector_channels),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(selector_channels, 3, 1)
        nn.init.zeros_(self.output.weight)
        initial_error = 10.0 / float(error_scale)
        initial_bias = math.log(math.expm1(initial_error))
        nn.init.constant_(self.output.bias, initial_bias)
        self.error_scale = float(error_scale)

    @staticmethod
    def _branch(
        input_channels: int, hidden_channels: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                input_channels, hidden_channels, 3, padding=1
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(
                hidden_channels, hidden_channels, 3, padding=1
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )

    def forward(
        self,
        direct_hidden: torch.Tensor,
        hierarchical_hidden: torch.Tensor,
        direct_applied_delta: torch.Tensor,
        hierarchical_applied_delta: torch.Tensor,
        direct_edit_probability: torch.Tensor,
        hierarchical_edit_probability: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        max_delta: float,
    ) -> torch.Tensor:
        scale = max(1.0, float(max_delta))
        features = torch.cat(
            (
                self.direct_projection(direct_hidden),
                self.hierarchical_projection(hierarchical_hidden),
                direct_applied_delta / scale,
                hierarchical_applied_delta / scale,
                (
                    direct_applied_delta
                    - hierarchical_applied_delta
                ).abs()
                / scale,
                direct_edit_probability[:, None],
                hierarchical_edit_probability[:, None],
                PatchSelector64._guide_edge(guide_rgb),
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        local = self.local(F.avg_pool2d(features, 4, 4))
        context = self.context(F.avg_pool2d(features, 8, 8))
        context = F.interpolate(
            context, size=local.shape[-2:], mode="bilinear"
        )
        raw = self.output(self.fusion(torch.cat((local, context), dim=1)))
        return F.softplus(raw) * self.error_scale


class RegretSelectorRenderer64(nn.Module):
    """Frozen v1.1 candidates with sparse edits and regret prediction."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        gate_projection_channels: int = 8,
        gate_hidden_channels: int = 32,
        regret_projection_channels: int = 12,
        regret_hidden_channels: int = 64,
        regret_error_scale: float = 32.0,
        gate_threshold: float = 0.5,
        noncircular_gate_threshold: float | None = None,
        regret_margin: float = 0.0,
        hierarchical_regret_bias: float = 0.0,
        force_hierarchical: bool = False,
        fast_hierarchical_inference: bool = False,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = ResidualSelectorRenderer64.from_config(
            base_renderer_config
        )
        hidden_channels = int(
            base_renderer_config["base_renderer"].get(
                "hidden_channels64", 192
            )
        )
        self.direct_gate = SparseCandidateGate(
            hidden_channels,
            projection_channels=gate_projection_channels,
            gate_channels=gate_hidden_channels,
        )
        self.hierarchical_gate = SparseCandidateGate(
            hidden_channels,
            projection_channels=gate_projection_channels,
            gate_channels=gate_hidden_channels,
        )
        self.regret_selector = MultiScaleRegretSelector(
            hidden_channels,
            projection_channels=regret_projection_channels,
            selector_channels=regret_hidden_channels,
            error_scale=regret_error_scale,
        )
        self.gate_threshold = float(gate_threshold)
        self.noncircular_gate_threshold = (
            None
            if noncircular_gate_threshold is None
            else float(noncircular_gate_threshold)
        )
        self.regret_margin = float(regret_margin)
        self.hierarchical_regret_bias = float(
            hierarchical_regret_bias
        )
        self.force_hierarchical = bool(force_hierarchical)
        self.fast_hierarchical_inference = bool(
            fast_hierarchical_inference
        )
        self.freeze_base_renderer = bool(freeze_base_renderer)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> RegretSelectorRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v12 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            gate_projection_channels=int(
                config.get("gate_projection_channels", 8)
            ),
            gate_hidden_channels=int(
                config.get("gate_hidden_channels", 32)
            ),
            regret_projection_channels=int(
                config.get("regret_projection_channels", 12)
            ),
            regret_hidden_channels=int(
                config.get("regret_hidden_channels", 64)
            ),
            regret_error_scale=float(
                config.get("regret_error_scale", 32.0)
            ),
            gate_threshold=float(config.get("gate_threshold", 0.5)),
            noncircular_gate_threshold=(
                None
                if config.get("noncircular_gate_threshold") is None
                else float(config["noncircular_gate_threshold"])
            ),
            regret_margin=float(config.get("regret_margin", 0.0)),
            hierarchical_regret_bias=float(
                config.get("hierarchical_regret_bias", 0.0)
            ),
            force_hierarchical=bool(
                config.get("force_hierarchical", False)
            ),
            fast_hierarchical_inference=bool(
                config.get("fast_hierarchical_inference", False)
            ),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> RegretSelectorRenderer64:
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
            base = self.base_renderer.candidate_features(reference)
        direct_gate = self.direct_gate(
            base["direct_hidden"],
            base["direct_delta"],
            base["guide_rgb"],
            base["alpha_coverage"],
            self.base_renderer.max_rgb_delta,
        )
        hierarchical_gate = self.hierarchical_gate(
            base["hierarchical_hidden"],
            base["hierarchical_delta"],
            base["guide_rgb"],
            base["alpha_coverage"],
            self.base_renderer.max_rgb_delta,
        )
        direct_probability = direct_gate.float().softmax(dim=1)[:, 1]
        hierarchical_probability = (
            hierarchical_gate.float().softmax(dim=1)[:, 1]
        )
        renderer32 = self.base_renderer.base_renderer.renderer32
        if (
            self.noncircular_gate_threshold is not None
            and renderer32.noncircular_circle_template.numel() > 0
        ):
            noncircular_route = renderer32._noncircular_route(reference)
        else:
            noncircular_route = torch.zeros(
                reference.shape[0],
                device=reference.device,
                dtype=torch.bool,
            )
        if gate_threshold is None:
            threshold: float | torch.Tensor = self.gate_threshold
            if self.noncircular_gate_threshold is not None:
                threshold = torch.where(
                    noncircular_route,
                    torch.full_like(
                        noncircular_route,
                        self.noncircular_gate_threshold,
                        dtype=direct_probability.dtype,
                    ),
                    torch.full_like(
                        noncircular_route,
                        self.gate_threshold,
                        dtype=direct_probability.dtype,
                    ),
                )
        else:
            threshold = gate_threshold
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(
                device=direct_probability.device,
                dtype=direct_probability.dtype,
            ).reshape(-1, 1, 1)
        direct_mask = direct_probability >= threshold
        hierarchical_mask = hierarchical_probability >= threshold
        direct_applied = (
            base["direct_delta"] * direct_mask[:, None]
        )
        hierarchical_applied = (
            base["hierarchical_delta"]
            * hierarchical_mask[:, None]
        )
        guide = base["guide_rgb"].float()
        sparse_direct = (guide + direct_applied).clamp(0.0, 255.0)
        sparse_hierarchical = (
            guide + hierarchical_applied
        ).clamp(0.0, 255.0)
        if self.force_hierarchical:
            predicted_regret = torch.zeros(
                reference.shape[0],
                3,
                16,
                16,
                device=reference.device,
                dtype=direct_applied.dtype,
            )
        else:
            predicted_regret = self.regret_selector(
                base["direct_hidden"],
                base["hierarchical_hidden"],
                direct_applied,
                hierarchical_applied,
                direct_probability,
                hierarchical_probability,
                base["guide_rgb"],
                base["alpha_coverage"],
                self.base_renderer.max_rgb_delta,
            )
        return {
            **base,
            "direct_gate_logits": direct_gate,
            "hierarchical_gate_logits": hierarchical_gate,
            "direct_edit_probability": direct_probability,
            "hierarchical_edit_probability": hierarchical_probability,
            "sparse_direct_rgb": sparse_direct,
            "sparse_hierarchical_rgb": sparse_hierarchical,
            "predicted_regret_patch": predicted_regret,
            "noncircular_route": noncircular_route,
        }

    @staticmethod
    def _candidates(
        outputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        return torch.stack(
            (
                outputs["guide_rgb"].float(),
                outputs["sparse_direct_rgb"],
                outputs["sparse_hierarchical_rgb"],
            ),
            dim=1,
        ).round().clamp(0, 255).long()

    def decode64(
        self,
        outputs: Mapping[str, torch.Tensor],
        *,
        regret_margin: float | None = None,
        hierarchical_regret_bias: float | None = None,
    ) -> torch.Tensor:
        if self.force_hierarchical:
            return self.decode_candidate(outputs, 2)
        regrets = outputs["predicted_regret_patch"].float().clone()
        bias = (
            self.hierarchical_regret_bias
            if hierarchical_regret_bias is None
            else float(hierarchical_regret_bias)
        )
        regrets[:, 2] -= bias
        alternative_regret, alternative_index = regrets[:, 1:].min(
            dim=1
        )
        improvement = regrets[:, 0] - alternative_regret
        margin = (
            self.regret_margin
            if regret_margin is None
            else float(regret_margin)
        )
        route_patch = alternative_index + 1
        route_patch = torch.where(
            improvement >= margin,
            route_patch,
            torch.zeros_like(route_patch),
        )
        route = F.interpolate(
            route_patch[:, None].float(),
            size=(64, 64),
            mode="nearest",
        )[:, 0].long()
        candidates = self._candidates(outputs)
        index = route[:, None, None].expand(-1, 1, 3, -1, -1)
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
        rgb = self._candidates(outputs)[:, route]
        alpha = (outputs["alpha_coverage"] >= 0.5).long()
        rgb = rgb * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def hierarchical_sparse_features(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute the promoted sparse hierarchical candidate only."""
        base = self.base_renderer.hierarchical_candidate_features(
            reference
        )
        gate = self.hierarchical_gate(
            base["hierarchical_hidden"],
            base["hierarchical_delta"],
            base["guide_rgb"],
            base["alpha_coverage"],
            self.base_renderer.max_rgb_delta,
        )
        edit_probability = gate.float().softmax(dim=1)[:, 1]
        renderer32 = self.base_renderer.base_renderer.renderer32
        if (
            self.noncircular_gate_threshold is not None
            and renderer32.noncircular_circle_template.numel() > 0
        ):
            noncircular_route = renderer32._noncircular_route(reference)
        else:
            noncircular_route = torch.zeros(
                reference.shape[0],
                device=reference.device,
                dtype=torch.bool,
            )
        threshold: float | torch.Tensor = self.gate_threshold
        if self.noncircular_gate_threshold is not None:
            threshold = torch.where(
                noncircular_route,
                torch.full_like(
                    noncircular_route,
                    self.noncircular_gate_threshold,
                    dtype=edit_probability.dtype,
                ),
                torch.full_like(
                    noncircular_route,
                    self.gate_threshold,
                    dtype=edit_probability.dtype,
                ),
            ).reshape(-1, 1, 1)
        applied = base["hierarchical_delta"] * (
            edit_probability >= threshold
        )[:, None]
        sparse_rgb = (
            base["guide_rgb"].float() + applied
        ).clamp(0, 255)
        return {
            **base,
            "hierarchical_gate_logits": gate,
            "hierarchical_edit_probability": edit_probability,
            "hierarchical_applied_delta": applied,
            "sparse_hierarchical_rgb": sparse_rgb,
            "noncircular_route": noncircular_route,
        }

    def _fast_hierarchical_prediction(
        self, reference: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.hierarchical_sparse_features(reference)
        rgb = (
            outputs["sparse_hierarchical_rgb"]
            .round()
            .clamp(0, 255)
            .long()
        )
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
            raise ValueError("v1.2 supports only 32px and 64px output")
        if (
            self.force_hierarchical
            and self.fast_hierarchical_inference
        ):
            return self._fast_hierarchical_prediction(reference)
        return self.decode64(self(reference))
