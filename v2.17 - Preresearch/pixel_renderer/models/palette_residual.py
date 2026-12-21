"""v1.11 learned bounded palette-aware 64px residual."""

# The 64 px head proposes a limited colour adjustment to the base render.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .consolidated import ConsolidatedRenderer64
from .spatial import colour_edges, residual_branch


class PaletteResidualHead64(nn.Module):
    """Propose bounded detail corrections and predict patch regret."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 24,
        residual_channels: int = 72,
        maximum_delta: float = 12.0,
        maximum_palette_pull: float = 4.0,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        if 64 % patch_size:
            raise ValueError("patch_size must divide 64")
        # Bound the initial edit and the subsequent palette adjustment separately.
        self.maximum_delta = float(maximum_delta)
        self.maximum_palette_pull = float(maximum_palette_pull)
        self.patch_size = int(patch_size)
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        input_channels = projection_channels + 12
        # The wider branch sees more context around each local edge.
        self.local = residual_branch(input_channels, residual_channels, 1)
        self.context = residual_branch(input_channels, residual_channels, 2)
        self.fusion = nn.Sequential(
            nn.Conv2d(
                residual_channels * 2,
                residual_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, residual_channels),
            nn.SiLU(),
            nn.Conv2d(
                residual_channels,
                residual_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, residual_channels),
            nn.SiLU(),
        )
        self.delta_output = nn.Conv2d(residual_channels, 3, 1)
        self.palette_pull_output = nn.Conv2d(
            residual_channels, 1, 1
        )
        # Score the candidate only after both corrections are available.
        self.selector = nn.Sequential(
            nn.Conv2d(
                residual_channels + 4,
                residual_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, residual_channels),
            nn.SiLU(),
        )
        self.route_output = nn.Conv2d(residual_channels, 2, 1)
        self.difficulty_output = nn.Conv2d(residual_channels, 1, 1)
        nn.init.zeros_(self.delta_output.weight)
        nn.init.zeros_(self.delta_output.bias)
        nn.init.zeros_(self.palette_pull_output.weight)
        nn.init.constant_(self.palette_pull_output.bias, -3.0)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            self.route_output.bias.copy_(torch.tensor([2.0, -2.0]))
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        safe_rgb: torch.Tensor,
        selected32: torch.Tensor,
        alpha_coverage: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Align the smaller guide with the pixels being corrected.
        up32 = F.interpolate(
            selected32.float(), size=(64, 64), mode="nearest"
        )
        # Include colour differences and edges from both resolutions.
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                safe_rgb.float() / 127.5 - 1.0,
                up32 / 127.5 - 1.0,
                (safe_rgb.float() - up32) / 32.0,
                colour_edges(safe_rgb)[:, None],
                colour_edges(up32)[:, None],
                alpha_coverage[:, None].float(),
            ),
            dim=1,
        )
        # Mix local evidence with the wider neighbourhood before predicting RGB.
        fused = self.fusion(
            torch.cat((self.local(features), self.context(features)), dim=1)
        )
        delta = self.delta_output(fused).tanh() * self.maximum_delta
        # Clip the first edit before applying the palette adjustment.
        raw = (safe_rgb.float() + delta).clamp(0.0, 255.0)
        # Let the model decide how far to pull the corrected colour towards the palette.
        palette_pull_probability = self.palette_pull_output(fused).sigmoid()
        palette_shift = (up32 - raw).clamp(
            -self.maximum_palette_pull, self.maximum_palette_pull
        )
        candidate = (
            raw + palette_pull_probability * palette_shift
        ).clamp(0.0, 255.0)
        # Give the selector both the proposal and the evidence behind it.
        selector_features = self.selector(
            torch.cat(
                (
                    fused,
                    (candidate - safe_rgb.float()) / max(
                        self.maximum_delta, 1.0
                    ),
                    delta.abs().mean(dim=1, keepdim=True)
                    / max(self.maximum_delta, 1.0),
                ),
                dim=1,
            )
        )
        # Pool the evidence for a single decision per patch.
        patch_features = F.avg_pool2d(
            selector_features, self.patch_size, self.patch_size
        )
        return {
            "residual_delta64": delta,
            "raw_residual64_rgb": raw,
            "palette_pull_probability64": palette_pull_probability[:, 0],
            "palette_shift64": palette_shift,
            "residual_candidate64_rgb": candidate,
            "residual_route_logits_patch": self.route_output(patch_features),
            "residual_difficulty_patch": F.softplus(
                self.difficulty_output(patch_features)
            )[:, 0],
        }


class PaletteResidualRenderer64(nn.Module):
    """Frozen v1.10.1 plus a learned, no-regret 64px residual."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        hidden_channels: int = 192,
        projection_channels: int = 24,
        residual_channels: int = 72,
        maximum_delta: float = 12.0,
        maximum_palette_pull: float = 4.0,
        patch_size: int = 4,
        route_confidence_threshold: float = 0.75,
        noncircular_route_confidence_threshold: float | None = None,
    ) -> None:
        super().__init__()
        self.base_renderer = ConsolidatedRenderer64.from_config(
            base_renderer_config
        )
        self.residual_head = PaletteResidualHead64(
            hidden_channels,
            projection_channels=projection_channels,
            residual_channels=residual_channels,
            maximum_delta=maximum_delta,
            maximum_palette_pull=maximum_palette_pull,
            patch_size=patch_size,
        )
        self.patch_size = int(patch_size)
        self.route_confidence_threshold = float(
            route_confidence_threshold
        )
        self.noncircular_route_confidence_threshold = (
            None
            if noncircular_route_confidence_threshold is None
            else float(noncircular_route_confidence_threshold)
        )
        self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> PaletteResidualRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v111 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            hidden_channels=int(config.get("hidden_channels", 192)),
            projection_channels=int(
                config.get("projection_channels", 24)
            ),
            residual_channels=int(config.get("residual_channels", 72)),
            maximum_delta=float(config.get("maximum_delta", 12.0)),
            maximum_palette_pull=float(
                config.get("maximum_palette_pull", 4.0)
            ),
            patch_size=int(config.get("patch_size", 4)),
            route_confidence_threshold=float(
                config.get("route_confidence_threshold", 0.75)
            ),
            noncircular_route_confidence_threshold=(
                None
                if config.get(
                    "noncircular_route_confidence_threshold"
                )
                is None
                else float(
                    config["noncircular_route_confidence_threshold"]
                )
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _pixel_selection(
        selected_patch: torch.Tensor, size: int
    ) -> torch.Tensor:
        return F.interpolate(
            selected_patch[:, None].float(),
            size=(size, size),
            mode="nearest",
        )[:, 0].bool()

    def forward(
        self,
        reference: torch.Tensor,
        *,
        route_confidence_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer(reference)
        # Keep the previous selection available as the fallback.
        safe = base["selected_rgb"].float()
        # The correction changes colour while preserving the existing mask.
        alpha = base["alpha_coverage"].float()
        proposal = self.residual_head(
            base["hidden64"], safe, base["selected32"][:, :3], alpha
        )
        probability_patch = (
            proposal["residual_route_logits_patch"].float().softmax(dim=1)
        )
        edit_probability_patch = probability_patch[:, 1]
        threshold: float | torch.Tensor = (
            self.route_confidence_threshold
            if route_confidence_threshold is None
            else float(route_confidence_threshold)
        )
        if (
            route_confidence_threshold is None
            and self.noncircular_route_confidence_threshold is not None
        ):
            noncircular = base["noncircular_route"].bool()
            # Choose the acceptance threshold separately for each silhouette.
            threshold = torch.where(
                noncircular,
                torch.full_like(
                    noncircular,
                    self.noncircular_route_confidence_threshold,
                    dtype=edit_probability_patch.dtype,
                ),
                torch.full_like(
                    noncircular,
                    self.route_confidence_threshold,
                    dtype=edit_probability_patch.dtype,
                ),
            )[:, None, None]
        selected_patch = edit_probability_patch >= threshold
        # Expand the patch mask before choosing between the two renders.
        selected = self._pixel_selection(selected_patch, 64)
        # Use the proposed RGB only where the patch gate opened.
        candidate = proposal["residual_candidate64_rgb"]
        selected_rgb = torch.where(selected[:, None], candidate, safe)
        edit_probability = F.interpolate(
            edit_probability_patch[:, None],
            size=(64, 64),
            mode="nearest",
        )[:, 0]
        # Keep a probability-weighted blend alongside the discrete selection.
        soft = (
            safe * (1.0 - edit_probability[:, None])
            + candidate * edit_probability[:, None]
        )
        return {
            **base,
            **proposal,
            "v1.10.1_safe64_rgb": safe,
            "residual_route_probability_patch": probability_patch,
            "residual_edit_probability_patch": edit_probability_patch,
            "residual_selected_patch": selected_patch,
            "residual_selected": selected,
            "soft_selected64_rgb": soft,
            "selected_rgb": selected_rgb,
            "alpha_coverage": alpha,
        }

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.base_renderer._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )
