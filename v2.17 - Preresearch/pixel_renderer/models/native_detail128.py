"""v2.1 native-detail refinement and four-route 128px selection."""

# Native detail is an additional candidate for the 128 px selector.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .hierarchy128 import HierarchicalRenderer128
from .spatial import colour_edges


class NativeDetailHead128(nn.Module):
    """Extract reference-supported detail missing from the inherited 64px render."""

    def __init__(
        self,
        reference_channels: int = 96,
        base_hidden_channels: int = 96,
        reference_projection_channels: int = 32,
        base_projection_channels: int = 24,
        feature_channels: int = 96,
        decoder_blocks: int = 3,
        maximum_detail_delta: float = 12.0,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        if 128 % patch_size:
            raise ValueError("patch_size must divide 128")
        self.maximum_detail_delta = float(maximum_detail_delta)
        self.patch_size = int(patch_size)
        # Project the source and the base render separately before comparing them.
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, reference_projection_channels, 1),
            nn.GroupNorm(1, reference_projection_channels),
            nn.SiLU(),
        )
        self.base_projection = nn.Sequential(
            nn.Conv2d(base_hidden_channels, base_projection_channels, 1),
            nn.GroupNorm(1, base_projection_channels),
            nn.SiLU(),
        )
        # Two projected learned tensors, four RGB guides, three RGB
        # disagreements, four edge maps, and two alpha maps.
        input_channels = (
            reference_projection_channels
            + base_projection_channels
            + 12
            + 9
            + 4
            + 2
        )
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[
                ResidualBlock(feature_channels, feature_channels)
                for _ in range(decoder_blocks)
            ]
        )
        # Predict the colour change and how strongly to apply it at each pixel.
        self.detail_output = nn.Conv2d(feature_channels, 3, 1)
        self.detail_admission_output = nn.Conv2d(feature_channels, 1, 1)
        selector_channels = feature_channels + 12 + 4
        self.selector = nn.Sequential(
            nn.Conv2d(selector_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        # The best route still needs permission to replace the base.
        self.route_output = nn.Conv2d(feature_channels, 4, 1)
        self.accept_output = nn.Conv2d(feature_channels, 1, 1)
        self.difficulty_output = nn.Conv2d(feature_channels, 1, 1)
        nn.init.zeros_(self.detail_output.weight)
        nn.init.zeros_(self.detail_output.bias)
        nn.init.zeros_(self.detail_admission_output.weight)
        nn.init.constant_(self.detail_admission_output.bias, -1.5)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            self.route_output.bias.copy_(torch.tensor([-1.0, -1.0, 1.0, -1.0]))
        nn.init.zeros_(self.accept_output.weight)
        nn.init.constant_(self.accept_output.bias, -2.0)
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)

    def forward(
        self,
        reference128: torch.Tensor,
        base_hidden128: torch.Tensor,
        nearest_rgb: torch.Tensor,
        area_rgb: torch.Tensor,
        up64_rgb: torch.Tensor,
        base_v20_rgb: torch.Tensor,
        nearest_alpha: torch.Tensor,
        area_alpha: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        features = torch.cat(
            (
                self.reference_projection(reference128),
                self.base_projection(base_hidden128),
                nearest_rgb / 127.5 - 1.0,
                area_rgb / 127.5 - 1.0,
                up64_rgb / 127.5 - 1.0,
                base_v20_rgb / 127.5 - 1.0,
                (nearest_rgb - area_rgb) / 32.0,
                (area_rgb - up64_rgb) / 32.0,
                (base_v20_rgb - up64_rgb) / 16.0,
                colour_edges(nearest_rgb)[:, None],
                colour_edges(area_rgb)[:, None],
                colour_edges(up64_rgb)[:, None],
                colour_edges(base_v20_rgb)[:, None],
                nearest_alpha[:, None],
                area_alpha[:, None],
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        # Limit how far the native proposal can move each colour channel.
        detail_delta = (
            self.detail_output(hidden).tanh() * self.maximum_detail_delta
        )
        detail_admission_logits = self.detail_admission_output(hidden)
        detail_admission = detail_admission_logits.sigmoid()
        # Scale the detail correction by how strongly the head favours it.
        native_candidate = (
            up64_rgb + detail_admission * detail_delta
        ).clamp(0.0, 255.0)
        # Keep the route order consistent with the selector's output channels.
        route_candidates = torch.stack(
            (nearest_rgb, area_rgb, up64_rgb, native_candidate), dim=1
        )
        # Show the selector where the candidates disagree.
        candidate_difference = (
            route_candidates - base_v20_rgb[:, None]
        ) / max(self.maximum_detail_delta, 1.0)
        selector_features = self.selector(
            torch.cat(
                (
                    hidden,
                    candidate_difference.flatten(1, 2),
                    candidate_difference.abs().mean(dim=2),
                ),
                dim=1,
            )
        )
        # Pool the evidence before scoring the patch as a whole.
        patch = F.avg_pool2d(
            selector_features, self.patch_size, self.patch_size
        )
        return {
            "native_hidden128": hidden,
            "native_detail_delta128": detail_delta,
            "native_detail_admission_logits128": detail_admission_logits[:, 0],
            "native_detail_admission128": detail_admission[:, 0],
            "native_candidate128_rgb": native_candidate,
            "route_candidates128_rgb": route_candidates,
            "route128_logits_patch_v21": self.route_output(patch),
            "accept128_logits_patch_v21": self.accept_output(patch)[:, 0],
            "difficulty128_patch_v21": F.softplus(
                self.difficulty_output(patch)
            )[:, 0],
        }


class NativeDetailRenderer128(nn.Module):
    """Frozen v2.0 plus native D128 detail and guarded four-route selection."""

    max_resolution = 128
    # These names follow the order of the candidate tensor.
    route_names = ("nearest", "area", "up64", "native")

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        base_hidden_channels: int = 96,
        reference_projection_channels: int = 32,
        base_projection_channels: int = 24,
        feature_channels: int = 96,
        decoder_blocks: int = 3,
        maximum_detail_delta: float = 12.0,
        patch_size: int = 8,
        route_confidence_threshold: float = 1.000001,
        minimum_reference_disagreement: float = 0.0,
        native_detail_strength: float = 0.25,
        native_detail_block_size: int = 2,
    ) -> None:
        super().__init__()
        self.base_renderer = HierarchicalRenderer128.from_config(
            base_renderer_config
        )
        self.detail_head = NativeDetailHead128(
            reference_channels=reference_channels,
            base_hidden_channels=base_hidden_channels,
            reference_projection_channels=reference_projection_channels,
            base_projection_channels=base_projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            maximum_detail_delta=maximum_detail_delta,
            patch_size=patch_size,
        )
        self.patch_size = int(patch_size)
        self.route_confidence_threshold = float(route_confidence_threshold)
        self.minimum_reference_disagreement = float(
            minimum_reference_disagreement
        )
        # The detail grid controls how far neighbouring pixels share a correction.
        self.native_detail_strength = float(native_detail_strength)
        self.native_detail_block_size = int(native_detail_block_size)
        if 128 % self.native_detail_block_size:
            raise ValueError("native_detail_block_size must divide 128")
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> NativeDetailRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v21 config requires base_renderer")
        return cls(
            base_renderer_config=base,
            reference_channels=int(config.get("reference_channels", 96)),
            base_hidden_channels=int(config.get("base_hidden_channels", 96)),
            reference_projection_channels=int(
                config.get("reference_projection_channels", 32)
            ),
            base_projection_channels=int(
                config.get("base_projection_channels", 24)
            ),
            feature_channels=int(config.get("feature_channels", 96)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            maximum_detail_delta=float(
                config.get("maximum_detail_delta", 12.0)
            ),
            patch_size=int(config.get("patch_size", 8)),
            route_confidence_threshold=float(
                config.get("route_confidence_threshold", 1.000001)
            ),
            minimum_reference_disagreement=float(
                config.get("minimum_reference_disagreement", 0.0)
            ),
            native_detail_strength=float(
                config.get("native_detail_strength", 0.25)
            ),
            native_detail_block_size=int(
                config.get("native_detail_block_size", 2)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def forward(
        self,
        reference: torch.Tensor,
        *,
        route_confidence_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer(reference)
            # Decode the lower stage once so the selector can reuse its pixels.
            base_pixels = self.base_renderer.decode128(base)
        proposal = self.detail_head(
            base["reference128"],
            base["hidden128"],
            base["nearest128_rgb"],
            base["area128_rgb"],
            base["up64_rgb"],
            base_pixels[:, :3].float(),
            base["alpha_coverage128"],
            base["area_alpha_coverage128"],
        )
        raw_native = proposal["native_candidate128_rgb"]
        # Isolate the correction before smoothing it across nearby pixels.
        raw_detail = raw_native - base_pixels[:, :3].float()
        coherent_detail = F.avg_pool2d(
            raw_detail,
            self.native_detail_block_size,
            self.native_detail_block_size,
        )
        # Spread each averaged correction back over its original footprint.
        coherent_detail = F.interpolate(
            coherent_detail, size=(128, 128), mode="nearest"
        )
        # Add the shared correction back to the full-resolution colours.
        native_candidate = (
            base_pixels[:, :3].float()
            + self.native_detail_strength * coherent_detail
        ).clamp(0.0, 255.0)
        route_candidates = proposal["route_candidates128_rgb"].clone()
        # Replace the native slot with the spatially consistent proposal.
        route_candidates[:, 3] = native_candidate
        proposal = {
            **proposal,
            "raw_native_candidate128_rgb": raw_native,
            "coherent_native_detail128": coherent_detail,
            "native_candidate128_rgb": native_candidate,
            "route_candidates128_rgb": route_candidates,
        }
        probability_patch = proposal[
            "route128_logits_patch_v21"
        ].float().softmax(dim=1)
        # Route confidence and permission to edit are separate predictions.
        confidence_patch, route_patch = probability_patch.max(dim=1)
        accept_probability_patch = proposal[
            "accept128_logits_patch_v21"
        ].float().sigmoid()
        threshold = (
            self.route_confidence_threshold
            if route_confidence_threshold is None
            else float(route_confidence_threshold)
        )
        accepted_patch = accept_probability_patch >= threshold
        # Check how much the reference disagrees with the existing render.
        reference_disagreement = (
            base["area128_rgb"] - base["up64_rgb"]
        ).abs().mean(dim=(1, 2, 3)) / 255.0
        specialist_route = (
            reference_disagreement
            >= self.minimum_reference_disagreement
        )
        # A confident patch still needs the image to qualify for this specialist.
        accepted_patch = accepted_patch & specialist_route[:, None, None]
        route_patch = torch.where(
            specialist_route[:, None, None],
            torch.full_like(route_patch, 3),
            route_patch,
        )
        # Expand patch indices before gathering individual pixel colours.
        route = F.interpolate(
            route_patch[:, None].float(), size=(128, 128), mode="nearest"
        )[:, 0].long()
        accepted = F.interpolate(
            accepted_patch[:, None].float(), size=(128, 128), mode="nearest"
        )[:, 0].bool()
        gather = route[:, None, None].expand(-1, 1, 3, -1, -1)
        # Take RGB from the chosen route at each output pixel.
        routed = proposal["route_candidates128_rgb"].gather(1, gather).squeeze(1)
        selected_rgb = torch.where(
            accepted[:, None], routed, base_pixels[:, :3].float()
        )
        return {
            **base,
            **proposal,
            "base_v20_rgb": base_pixels[:, :3].float(),
            "base_v20_pixels": base_pixels,
            "route128_probability_patch_v21": probability_patch,
            "route128_confidence_patch_v21": confidence_patch,
            "accept128_probability_patch_v21": accept_probability_patch,
            "reference_disagreement_v21": reference_disagreement,
            "selected_route128_patch_v21": route_patch,
            "accepted_route128_patch_v21": accepted_patch,
            "selected_route128_v21": route,
            "accepted_route128_v21": accepted,
            "selected128_rgb": selected_rgb,
        }
