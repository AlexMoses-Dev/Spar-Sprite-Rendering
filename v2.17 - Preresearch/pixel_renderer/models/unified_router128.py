"""v2.5 metadata-free routing across v2.4, expanded v2.0, and exact NN."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .hierarchy128 import HierarchyHead128
from .semantic_palette128 import SemanticPaletteGainRenderer128


class UnifiedRouteHead128(nn.Module):
    """Predict coherent expanded-specialist admission over the v2.4 fallback."""

    def __init__(
        self,
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 8,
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
        # Projected native-reference features, five RGB views, two RGB
        # disagreements, alpha, three edge maps, and one disagreement scalar.
        input_channels = projection_channels + 15 + 6 + 1 + 3 + 1
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[ResidualBlock(feature_channels, feature_channels) for _ in range(decoder_blocks)]
        )
        self.patch_output = nn.Conv2d(feature_channels, 1, 1)
        self.global_output = nn.Linear(feature_channels + 3, 1)
        self.exact_grid_output = nn.Linear(feature_channels + 3, 1)
        nn.init.zeros_(self.patch_output.weight)
        nn.init.constant_(self.patch_output.bias, -2.0)
        nn.init.zeros_(self.global_output.weight)
        nn.init.zeros_(self.global_output.bias)
        nn.init.zeros_(self.exact_grid_output.weight)
        nn.init.constant_(self.exact_grid_output.bias, -2.0)

    @staticmethod
    def _edge(rgb: torch.Tensor) -> torch.Tensor:
        values = rgb.float() / 255.0
        horizontal = F.pad(
            (values[:, :, :, 1:] - values[:, :, :, :-1]).abs().mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (values[:, :, 1:, :] - values[:, :, :-1, :]).abs().mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self,
        reference_features: torch.Tensor,
        nearest_rgb: torch.Tensor,
        area_rgb: torch.Tensor,
        old_rgb: torch.Tensor,
        expanded_rgb: torch.Tensor,
        up64_rgb: torch.Tensor,
        alpha: torch.Tensor,
        reference_disagreement: torch.Tensor,
        grid_errors: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        projected = self.reference_projection(reference_features)
        disagreement_map = reference_disagreement[:, None, None, None].expand(-1, 1, 128, 128)
        features = torch.cat(
            (
                projected,
                nearest_rgb / 127.5 - 1.0,
                area_rgb / 127.5 - 1.0,
                old_rgb / 127.5 - 1.0,
                expanded_rgb / 127.5 - 1.0,
                up64_rgb / 127.5 - 1.0,
                (expanded_rgb - old_rgb) / 32.0,
                (expanded_rgb - nearest_rgb) / 32.0,
                alpha[:, None],
                self._edge(nearest_rgb)[:, None],
                self._edge(old_rgb)[:, None],
                self._edge(expanded_rgb)[:, None],
                disagreement_map,
            ),
            dim=1,
        )
        decoded = self.decoder(self.input_projection(features))
        patch = F.avg_pool2d(decoded, self.patch_size, self.patch_size)
        global_features = torch.cat((decoded.mean(dim=(2, 3)), grid_errors), dim=1)
        global_logit = self.global_output(global_features)[:, 0]
        logit = self.patch_output(patch)[:, 0] + global_logit[:, None, None]
        exact_grid_logit = self.exact_grid_output(global_features)[:, 0]
        return {
            "expanded_route_logit_patch_v25": logit,
            "expanded_route_probability_patch_v25": logit.sigmoid(),
            "unified_router_hidden128_v25": decoded,
            "exact_grid_route_logit_v25": exact_grid_logit,
            "exact_grid_route_probability_v25": exact_grid_logit.sigmoid(),
        }


class UnifiedDomainRenderer128(nn.Module):
    """Frozen v2.4 plus a shared-lower expanded head and guarded router."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        icon_renderer_config: Mapping[str, object],
        expanded_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 8,
        expanded_route_threshold: float = 1.000001,
        exact_grid_threshold: float = 1.0e-8,
        exact_grid_route_threshold: float = 1.000001,
    ) -> None:
        super().__init__()
        self.icon_renderer = SemanticPaletteGainRenderer128.from_config(icon_renderer_config)
        self.expanded_head = HierarchyHead128(
            hidden_channels64=int(expanded_renderer_config.get("hidden_channels64", 192)),
            projection_channels=int(expanded_renderer_config.get("projection_channels", 32)),
            feature_channels=int(expanded_renderer_config.get("feature_channels", 96)),
            decoder_blocks=int(expanded_renderer_config.get("decoder_blocks", 4)),
            maximum_delta=float(expanded_renderer_config.get("maximum_delta", 16.0)),
            maximum_palette_pull=float(expanded_renderer_config.get("maximum_palette_pull", 3.0)),
            patch_size=int(expanded_renderer_config.get("patch_size", 8)),
        )
        self.expanded_route_confidence_threshold = float(
            expanded_renderer_config.get("route_confidence_threshold", 1.000001)
        )
        self.route_head = UnifiedRouteHead128(
            reference_channels=reference_channels,
            projection_channels=projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            patch_size=patch_size,
        )
        self.expanded_route_threshold = float(expanded_route_threshold)
        self.exact_grid_threshold = float(exact_grid_threshold)
        self.exact_grid_route_threshold = float(exact_grid_route_threshold)
        self.freeze_experts()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> UnifiedDomainRenderer128:
        icon = config.get("icon_renderer")
        expanded = config.get("expanded_renderer")
        if not isinstance(icon, Mapping) or not isinstance(expanded, Mapping):
            raise TypeError("hierarchical128_v25 requires icon_renderer and expanded_renderer")
        return cls(
            icon_renderer_config=icon,
            expanded_renderer_config=expanded,
            reference_channels=int(config.get("reference_channels", 96)),
            projection_channels=int(config.get("projection_channels", 12)),
            feature_channels=int(config.get("feature_channels", 48)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            patch_size=int(config.get("patch_size", 8)),
            expanded_route_threshold=float(config.get("expanded_route_threshold", 1.000001)),
            exact_grid_threshold=float(config.get("exact_grid_threshold", 1.0e-8)),
            exact_grid_route_threshold=float(config.get("exact_grid_route_threshold", 1.000001)),
        )

    def freeze_experts(self) -> None:
        for parameter in self.icon_renderer.parameters():
            parameter.requires_grad_(False)
        for parameter in self.expanded_head.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> UnifiedDomainRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.icon_renderer.eval()
        self.expanded_head.eval()
        return self

    def load_icon_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.icon_renderer.load_state_dict(state, strict=True)
        self.freeze_experts()

    def load_expanded_head_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.expanded_head.load_state_dict(state, strict=True)
        self.freeze_experts()

    @staticmethod
    def _decode(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        visible = (alpha >= 0.5).long()
        colour = rgb.round().clamp(0, 255).long() * visible[:, None]
        return torch.cat((colour, visible[:, None]), dim=1)

    @staticmethod
    def _nearest(reference: torch.Tensor, resolution: int) -> torch.Tensor:
        reduced = F.interpolate(reference, size=(resolution, resolution), mode="nearest-exact")
        rgb = ((reduced[:, :3] + 1.0) * 127.5).clamp(0, 255)
        alpha = reduced[:, 3] if reduced.shape[1] >= 4 else torch.ones_like(reduced[:, 0])
        return UnifiedDomainRenderer128._decode(rgb, alpha)

    @staticmethod
    def exact_grid_errors(reference: torch.Tensor) -> torch.Tensor:
        values = []
        for resolution in (32, 64, 128):
            reduced = F.interpolate(reference, size=(resolution, resolution), mode="nearest-exact")
            reconstructed = F.interpolate(reduced, size=reference.shape[-2:], mode="nearest-exact")
            values.append((reference - reconstructed).abs().mean(dim=(1, 2, 3)))
        return torch.stack(values, dim=1)

    def _expanded_rgb(
        self, base: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        proposal = self.expanded_head(
            base["hidden64"],
            base["nearest128_rgb"],
            base["area128_rgb"],
            base["up64_rgb"],
            base["up32_rgb"],
            base["alpha_coverage128"],
            base["area_alpha_coverage128"],
        )
        probability = proposal["route128_logits_patch"].float().softmax(dim=1)[:, 1]
        selected_patch = probability >= self.expanded_route_confidence_threshold
        selected = F.interpolate(selected_patch[:, None].float(), size=(128, 128), mode="nearest")[
            :, 0
        ].bool()
        rgb = torch.where(
            selected[:, None],
            proposal["candidate128_rgb"],
            base["nearest128_rgb"],
        )
        return rgb, {
            **proposal,
            "expanded_edit_probability_patch_v25": probability,
            "expanded_selected_patch_v25": selected_patch,
        }

    def forward(
        self,
        reference: torch.Tensor,
        *,
        expanded_route_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.icon_renderer(reference)
            old_pixels = self.icon_renderer.decode128(base)
            expanded_rgb, expanded = self._expanded_rgb(base)
        old_rgb = old_pixels[:, :3].float()
        grid_errors = self.exact_grid_errors(reference)
        router = self.route_head(
            base["reference128"],
            base["nearest128_rgb"],
            base["area128_rgb"],
            old_rgb,
            expanded_rgb,
            base["up64_rgb"],
            base["alpha_coverage128"],
            base["reference_disagreement_v21"],
            grid_errors,
        )
        threshold = (
            self.expanded_route_threshold
            if expanded_route_threshold is None
            else float(expanded_route_threshold)
        )
        expanded_patch = router["expanded_route_probability_patch_v25"] >= threshold
        expanded_mask = F.interpolate(
            expanded_patch[:, None].float(), size=(128, 128), mode="nearest"
        )[:, 0].bool()
        exact128 = grid_errors[:, 2] <= self.exact_grid_threshold
        exact_route = exact128 & (
            router["exact_grid_route_probability_v25"] >= self.exact_grid_route_threshold
        )
        selected_rgb = torch.where(expanded_mask[:, None], expanded_rgb, old_rgb)
        selected_rgb = torch.where(
            exact_route[:, None, None, None],
            base["nearest128_rgb"],
            selected_rgb,
        )
        selected32 = base["selected32"]
        selected64 = base["selected64"]
        nearest32 = self._nearest(reference, 32)
        nearest64 = self._nearest(reference, 64)
        if exact_route.any():
            selected32 = torch.where(exact_route[:, None, None, None], nearest32, selected32)
            selected64 = torch.where(exact_route[:, None, None, None], nearest64, selected64)
        route = torch.where(
            expanded_mask,
            torch.ones_like(expanded_mask, dtype=torch.long),
            torch.zeros_like(expanded_mask, dtype=torch.long),
        )
        route = torch.where(exact_route[:, None, None], torch.full_like(route, 2), route)
        return {
            **base,
            **expanded,
            **router,
            "old128_pixels_v25": old_pixels,
            "expanded128_rgb_v25": expanded_rgb,
            "grid_errors_v25": grid_errors,
            "exact_grid128_v25": exact128,
            "exact_grid_route_accepted_v25": exact_route,
            "selected_route128_v25": route,
            "selected128_rgb_v25": selected_rgb,
            "selected32": selected32,
            "selected64": selected64,
            "nearest32_pixels_v25": nearest32,
            "nearest64_pixels_v25": nearest64,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._decode(outputs["selected128_rgb_v25"], outputs["alpha_coverage128"])

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        outputs = self(reference)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        if resolution != 128:
            raise ValueError("v2.5 supports 32px, 64px, and 128px output")
        return self.decode128(outputs)
