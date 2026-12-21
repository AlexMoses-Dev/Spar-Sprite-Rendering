"""v2.6 hierarchy-conditioned discrete pixel-art refinement."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .unified_router128 import UnifiedDomainRenderer128


class PixelArtRefinementHead128(nn.Module):
    """Predict signed utility for three palette-preserving refinements."""

    candidate_count = 3

    def __init__(
        self,
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 2,
    ) -> None:
        super().__init__()
        if 128 % patch_size:
            raise ValueError("patch_size must divide 128")
        self.patch_size = int(patch_size)
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        # Native features, base/candidate/lower RGB, candidate deltas, alpha,
        # four edge maps, and the v2.5 route one-hot map.
        input_channels = projection_channels + 3 + 9 + 6 + 9 + 1 + 4 + 3
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[ResidualBlock(feature_channels, feature_channels) for _ in range(decoder_blocks)]
        )
        self.utility_output = nn.Conv2d(feature_channels, self.candidate_count, 1)
        nn.init.zeros_(self.utility_output.weight)
        nn.init.constant_(self.utility_output.bias, -1.0)

    @staticmethod
    def _edge(rgb: torch.Tensor) -> torch.Tensor:
        value = rgb.float() / 255.0
        horizontal = F.pad(
            (value[:, :, :, 1:] - value[:, :, :, :-1]).abs().mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (value[:, :, 1:, :] - value[:, :, :-1, :]).abs().mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self,
        reference_features: torch.Tensor,
        base_rgb: torch.Tensor,
        candidates: torch.Tensor,
        selected64: torch.Tensor,
        selected32: torch.Tensor,
        alpha: torch.Tensor,
        route128: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        up64 = F.interpolate(selected64[:, :3].float(), size=(128, 128), mode="nearest")
        up32 = F.interpolate(selected32[:, :3].float(), size=(128, 128), mode="nearest")
        candidate_channels = candidates.flatten(1, 2)
        delta_channels = (candidates - base_rgb[:, None]).flatten(1, 2)
        route_one_hot = F.one_hot(route128.long(), 3).permute(0, 3, 1, 2)
        features = torch.cat(
            (
                self.reference_projection(reference_features),
                base_rgb / 127.5 - 1.0,
                candidate_channels / 127.5 - 1.0,
                up64 / 127.5 - 1.0,
                up32 / 127.5 - 1.0,
                delta_channels / 32.0,
                alpha[:, None].float(),
                self._edge(base_rgb)[:, None],
                *[
                    self._edge(candidates[:, index])[:, None]
                    for index in range(self.candidate_count)
                ],
                route_one_hot.float(),
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        utility = F.avg_pool2d(self.utility_output(hidden), self.patch_size, self.patch_size)
        return {
            "pixel_art_refinement_hidden128_v26": hidden,
            "predicted_refinement_gain_patch_v26": utility,
        }


class PixelArtRefinementRenderer128(nn.Module):
    """Frozen v2.5 plus guarded discrete, hierarchy-aware refinement."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 2,
        refinement_gain_threshold: float = 1.0e9,
        refinement_grid_error_threshold: float = 1.0e9,
    ) -> None:
        super().__init__()
        self.base_renderer = UnifiedDomainRenderer128.from_config(base_renderer_config)
        self.refinement_head = PixelArtRefinementHead128(
            reference_channels=reference_channels,
            projection_channels=projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            patch_size=patch_size,
        )
        self.patch_size = int(patch_size)
        self.refinement_gain_threshold = float(refinement_gain_threshold)
        self.refinement_grid_error_threshold = float(refinement_grid_error_threshold)
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> PixelArtRefinementRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v26 requires base_renderer")
        return cls(
            base_renderer_config=base,
            reference_channels=int(config.get("reference_channels", 96)),
            projection_channels=int(config.get("projection_channels", 12)),
            feature_channels=int(config.get("feature_channels", 48)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            patch_size=int(config.get("patch_size", 2)),
            refinement_gain_threshold=float(config.get("refinement_gain_threshold", 1.0e9)),
            refinement_grid_error_threshold=float(
                config.get("refinement_grid_error_threshold", 1.0e9)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> PixelArtRefinementRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.base_renderer.eval()
        return self

    def load_base_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        self.freeze_base()

    @staticmethod
    def _shift(rgb: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        padded = F.pad(rgb.float(), (1, 1, 1, 1), mode="replicate")
        return padded[:, :, 1 + dy : 129 + dy, 1 + dx : 129 + dx]

    @staticmethod
    def _gather_candidate(candidates: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        return candidates.gather(
            1,
            choice[:, None, None].expand(-1, 1, 3, 128, 128),
        )[:, 0]

    def _hierarchy_candidate(
        self, base_rgb: torch.Tensor, selected64: torch.Tensor
    ) -> torch.Tensor:
        options = []
        rgb64 = selected64[:, :3].float()
        padded = F.pad(rgb64, (1, 1, 1, 1), mode="replicate")
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = padded[:, :, 1 + dy : 65 + dy, 1 + dx : 65 + dx]
                options.append(F.interpolate(shifted, size=(128, 128), mode="nearest"))
        palette = torch.stack(options, dim=1)
        distance = (palette - base_rgb[:, None]).abs().mean(dim=2)
        choice = distance.argmin(dim=1)
        return self._gather_candidate(palette, choice)

    def _neighbour_candidate(self, base_rgb: torch.Tensor) -> torch.Tensor:
        options = torch.stack(
            [self._shift(base_rgb, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
            dim=1,
        )
        local_mean = options.mean(dim=1)
        distance = (options - local_mean[:, None]).abs().mean(dim=2)
        choice = distance.argmin(dim=1)
        return self._gather_candidate(options, choice)

    @staticmethod
    def _cell_candidate(base_rgb: torch.Tensor) -> torch.Tensor:
        batch = base_rgb.shape[0]
        cells = base_rgb.reshape(batch, 3, 64, 2, 64, 2)
        cells = cells.permute(0, 2, 4, 3, 5, 1).reshape(batch, 64, 64, 4, 3)
        mean = cells.mean(dim=3, keepdim=True)
        choice = (cells - mean).abs().mean(dim=4).argmin(dim=3)
        chosen = cells.gather(3, choice[:, :, :, None, None].expand(-1, -1, -1, 1, 3))[:, :, :, 0]
        return chosen.permute(0, 3, 1, 2).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    def _candidates(self, base_rgb: torch.Tensor, selected64: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (
                self._hierarchy_candidate(base_rgb, selected64),
                self._neighbour_candidate(base_rgb),
                self._cell_candidate(base_rgb),
            ),
            dim=1,
        )

    def _refine(
        self,
        base: Mapping[str, torch.Tensor],
        *,
        refinement_gain_threshold: float | None = None,
        refinement_grid_error_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base_rgb = base["selected128_rgb_v25"].float()
            candidates = self._candidates(base_rgb, base["selected64"])
        refinement = self.refinement_head(
            base["reference128"],
            base_rgb,
            candidates,
            base["selected64"],
            base["selected32"],
            base["alpha_coverage128"],
            base["selected_route128_v25"],
        )
        gains = refinement["predicted_refinement_gain_patch_v26"]
        best_gain, choice_patch = gains.max(dim=1)
        threshold = (
            self.refinement_gain_threshold
            if refinement_gain_threshold is None
            else float(refinement_gain_threshold)
        )
        accepted_patch = best_gain >= threshold
        grid_threshold = (
            self.refinement_grid_error_threshold
            if refinement_grid_error_threshold is None
            else float(refinement_grid_error_threshold)
        )
        grid_accepted = base["grid_errors_v25"][:, 2] <= grid_threshold
        accepted_patch = accepted_patch & grid_accepted[:, None, None]
        choice = F.interpolate(choice_patch[:, None].float(), size=(128, 128), mode="nearest")[
            :, 0
        ].long()
        candidate = self._gather_candidate(candidates, choice)
        accepted = F.interpolate(accepted_patch[:, None].float(), size=(128, 128), mode="nearest")[
            :, 0
        ].bool()
        accepted = accepted & (base["alpha_coverage128"] >= 0.5)
        selected = torch.where(accepted[:, None], candidate, base_rgb)
        return {
            **base,
            **refinement,
            "refinement_candidates128_v26": candidates,
            "selected_refinement_candidate_patch_v26": choice_patch,
            "selected_refinement_gain_patch_v26": best_gain,
            "refinement_accepted_patch_v26": accepted_patch,
            "refinement_grid_accepted_v26": grid_accepted,
            "refinement_accepted128_v26": accepted,
            "selected128_rgb_v26": selected,
        }

    def forward(
        self,
        reference: torch.Tensor,
        *,
        refinement_gain_threshold: float | None = None,
        refinement_grid_error_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer(reference)
        return self._refine(
            base,
            refinement_gain_threshold=refinement_gain_threshold,
            refinement_grid_error_threshold=refinement_grid_error_threshold,
        )

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.base_renderer._decode(
            outputs["selected128_rgb_v26"], outputs["alpha_coverage128"]
        )

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        outputs = self.base_renderer(reference)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        if resolution != 128:
            raise ValueError("v2.6 supports 32px, 64px, and 128px output")
        grid_accepted = outputs["grid_errors_v25"][:, 2] <= self.refinement_grid_error_threshold
        if not bool(grid_accepted.any()):
            return self.base_renderer.decode128(outputs)
        return self.decode128(self._refine(outputs))
