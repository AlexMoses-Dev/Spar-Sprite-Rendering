"""v2.0 hierarchical 1024 -> 32 -> 64 -> 128px renderer."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .palette_residual import PaletteResidualRenderer64


class HierarchyHead128(nn.Module):
    """Fuse frozen lower-scale predictions with native 128px reference guides."""

    def __init__(
        self,
        hidden_channels64: int = 192,
        projection_channels: int = 32,
        feature_channels: int = 96,
        decoder_blocks: int = 4,
        maximum_delta: float = 16.0,
        maximum_palette_pull: float = 3.0,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        if 128 % patch_size:
            raise ValueError("patch_size must divide 128")
        self.maximum_delta = float(maximum_delta)
        self.maximum_palette_pull = float(maximum_palette_pull)
        self.patch_size = int(patch_size)
        self.hidden_projection = nn.Sequential(
            nn.Conv2d(hidden_channels64, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        # projected hidden + four RGB guides + two RGB disagreements +
        # three edge maps + nearest/area alpha coverage.
        input_channels = projection_channels + 12 + 6 + 3 + 2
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
        self.candidate_logits = nn.Conv2d(feature_channels, 3, 1)
        self.delta_output = nn.Conv2d(feature_channels, 3, 1)
        self.palette_pull_output = nn.Conv2d(feature_channels, 1, 1)
        self.selector = nn.Sequential(
            nn.Conv2d(feature_channels + 4, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.route_output = nn.Conv2d(feature_channels, 2, 1)
        self.difficulty_output = nn.Conv2d(feature_channels, 1, 1)
        nn.init.zeros_(self.delta_output.weight)
        nn.init.zeros_(self.delta_output.bias)
        nn.init.zeros_(self.palette_pull_output.weight)
        nn.init.constant_(self.palette_pull_output.bias, -3.0)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            self.route_output.bias.copy_(torch.tensor([2.0, -2.0]))
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)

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
        hidden64: torch.Tensor,
        nearest_rgb: torch.Tensor,
        area_rgb: torch.Tensor,
        up64_rgb: torch.Tensor,
        up32_rgb: torch.Tensor,
        nearest_alpha: torch.Tensor,
        area_alpha: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hidden = F.interpolate(
            self.hidden_projection(hidden64),
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )
        features = torch.cat(
            (
                hidden,
                nearest_rgb / 127.5 - 1.0,
                area_rgb / 127.5 - 1.0,
                up64_rgb / 127.5 - 1.0,
                up32_rgb / 127.5 - 1.0,
                (nearest_rgb - up64_rgb) / 32.0,
                (area_rgb - nearest_rgb) / 32.0,
                self._edge(nearest_rgb)[:, None],
                self._edge(area_rgb)[:, None],
                self._edge(up64_rgb)[:, None],
                nearest_alpha[:, None],
                area_alpha[:, None],
            ),
            dim=1,
        )
        decoded = self.decoder(self.input_projection(features))
        mixture_probability = self.candidate_logits(decoded).softmax(dim=1)
        candidates = torch.stack((nearest_rgb, area_rgb, up64_rgb), dim=1)
        mixture = (mixture_probability[:, :, None] * candidates).sum(dim=1)
        delta = self.delta_output(decoded).tanh() * self.maximum_delta
        raw = (mixture + delta).clamp(0.0, 255.0)
        palette_pull_probability = self.palette_pull_output(decoded).sigmoid()
        palette_shift = (up64_rgb - raw).clamp(
            -self.maximum_palette_pull, self.maximum_palette_pull
        )
        candidate = (
            raw + palette_pull_probability * palette_shift
        ).clamp(0.0, 255.0)
        selector_features = self.selector(
            torch.cat(
                (
                    decoded,
                    (candidate - nearest_rgb) / max(self.maximum_delta, 1.0),
                    delta.abs().mean(dim=1, keepdim=True)
                    / max(self.maximum_delta, 1.0),
                ),
                dim=1,
            )
        )
        patch = F.avg_pool2d(
            selector_features, self.patch_size, self.patch_size
        )
        return {
            "hidden128": decoded,
            "candidate_mixture128_probability": mixture_probability,
            "candidate_mixture128_rgb": mixture,
            "residual_delta128": delta,
            "palette_pull_probability128": palette_pull_probability[:, 0],
            "palette_shift128": palette_shift,
            "candidate128_rgb": candidate,
            "route128_logits_patch": self.route_output(patch),
            "difficulty128_patch": F.softplus(self.difficulty_output(patch))[:, 0],
        }


class HierarchicalRenderer128(nn.Module):
    """Frozen v1.11.1 lower stack plus a guarded native 128px stage."""

    max_resolution = 128

    def __init__(
        self,
        lower_renderer_config: Mapping[str, object],
        hidden_channels64: int = 192,
        projection_channels: int = 32,
        feature_channels: int = 96,
        decoder_blocks: int = 4,
        maximum_delta: float = 16.0,
        maximum_palette_pull: float = 3.0,
        patch_size: int = 8,
        route_confidence_threshold: float = 1.000001,
    ) -> None:
        super().__init__()
        self.lower_renderer = PaletteResidualRenderer64.from_config(
            lower_renderer_config
        )
        self.head128 = HierarchyHead128(
            hidden_channels64=hidden_channels64,
            projection_channels=projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            maximum_delta=maximum_delta,
            maximum_palette_pull=maximum_palette_pull,
            patch_size=patch_size,
        )
        self.patch_size = int(patch_size)
        self.route_confidence_threshold = float(route_confidence_threshold)
        self.freeze_lower()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> HierarchicalRenderer128:
        lower = config.get("lower_renderer")
        if not isinstance(lower, Mapping):
            raise TypeError("hierarchical128_v20 config requires lower_renderer")
        return cls(
            lower_renderer_config=lower,
            hidden_channels64=int(config.get("hidden_channels64", 192)),
            projection_channels=int(config.get("projection_channels", 32)),
            feature_channels=int(config.get("feature_channels", 96)),
            decoder_blocks=int(config.get("decoder_blocks", 4)),
            maximum_delta=float(config.get("maximum_delta", 16.0)),
            maximum_palette_pull=float(config.get("maximum_palette_pull", 3.0)),
            patch_size=int(config.get("patch_size", 8)),
            route_confidence_threshold=float(
                config.get("route_confidence_threshold", 1.000001)
            ),
        )

    def freeze_lower(self) -> None:
        self.lower_renderer.eval()
        for parameter in self.lower_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> HierarchicalRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.lower_renderer.eval()
        return self

    def load_lower_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.lower_renderer.load_state_dict(state, strict=True)
        self.freeze_lower()

    @staticmethod
    def _guides128(
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nearest = F.interpolate(
            reference, size=(128, 128), mode="nearest-exact"
        )
        area = F.interpolate(reference, size=(128, 128), mode="area")
        nearest_rgb = ((nearest[:, :3] + 1.0) * 127.5).clamp(0.0, 255.0)
        area_rgb = ((area[:, :3] + 1.0) * 127.5).clamp(0.0, 255.0)
        if reference.shape[1] < 4:
            nearest_alpha = torch.ones_like(nearest[:, 0])
            area_alpha = nearest_alpha
        else:
            nearest_alpha = nearest[:, 3].float()
            area_alpha = area[:, 3].float()
        return nearest_rgb, area_rgb, nearest_alpha, area_alpha

    @staticmethod
    def _decode_rgb(rgb: torch.Tensor, alpha_coverage: torch.Tensor) -> torch.Tensor:
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def forward(
        self,
        reference: torch.Tensor,
        *,
        route_confidence_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            lower = self.lower_renderer(reference)
            selected64 = self.lower_renderer.decode64(lower)
            selected32 = lower["selected32"]
        nearest, area, nearest_alpha, area_alpha = self._guides128(reference)
        up64 = F.interpolate(
            selected64[:, :3].float(), size=(128, 128), mode="nearest"
        )
        up32 = F.interpolate(
            selected32[:, :3].float(), size=(128, 128), mode="nearest"
        )
        proposal = self.head128(
            lower["hidden64"],
            nearest,
            area,
            up64,
            up32,
            nearest_alpha,
            area_alpha,
        )
        probability_patch = proposal["route128_logits_patch"].float().softmax(dim=1)
        edit_probability_patch = probability_patch[:, 1]
        threshold = (
            self.route_confidence_threshold
            if route_confidence_threshold is None
            else float(route_confidence_threshold)
        )
        selected_patch = edit_probability_patch >= threshold
        selected = F.interpolate(
            selected_patch[:, None].float(),
            size=(128, 128),
            mode="nearest",
        )[:, 0].bool()
        selected_rgb = torch.where(
            selected[:, None], proposal["candidate128_rgb"], nearest
        )
        return {
            **proposal,
            "selected32": selected32,
            "selected64": selected64,
            "hidden64": lower["hidden64"],
            "reference128": lower["reference128"],
            "nearest128_rgb": nearest,
            "area128_rgb": area,
            "up64_rgb": up64,
            "up32_rgb": up32,
            "alpha_coverage128": nearest_alpha,
            "area_alpha_coverage128": area_alpha,
            "route128_probability_patch": probability_patch,
            "edit128_probability_patch": edit_probability_patch,
            "selected128_patch": selected_patch,
            "selected128": selected,
            "selected128_rgb": selected_rgb,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected128_rgb"], outputs["alpha_coverage128"]
        )

    def decode_candidate128(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["candidate128_rgb"], outputs["alpha_coverage128"]
        )

    def decode_nearest128(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["nearest128_rgb"], outputs["alpha_coverage128"]
        )

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        if resolution in (32, 64):
            return self.lower_renderer.predict(reference, resolution=resolution)
        if resolution != 128:
            raise ValueError("v2.0 supports 32px, 64px, and 128px output")
        return self.decode128(self(reference))
