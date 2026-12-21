"""v2.7 jointly routed 32 -> 64 -> 128 pixel-art cascade."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .pixel_art_refinement128 import PixelArtRefinementRenderer128


class ScaleUtilityHead(nn.Module):
    """Predict whole-image utility for coherent discrete scale candidates."""

    def __init__(
        self,
        candidate_count: int,
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 2,
    ) -> None:
        super().__init__()
        if candidate_count < 2:
            raise ValueError("candidate_count must include a base and at least one proposal")
        self.candidate_count = int(candidate_count)
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        input_channels = (
            projection_channels
            + 4 * candidate_count
            + 4 * (candidate_count - 1)
            + candidate_count
            + 3
        )
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[ResidualBlock(feature_channels, feature_channels) for _ in range(decoder_blocks)]
        )
        self.output = nn.Linear(feature_channels + 3, candidate_count - 1)
        nn.init.zeros_(self.output.weight)
        nn.init.constant_(self.output.bias, -1.0)

    @staticmethod
    def _edge(candidate: torch.Tensor) -> torch.Tensor:
        rgb = candidate[:, :3].float() / 255.0
        horizontal = F.pad(
            (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self,
        reference_features: torch.Tensor,
        candidates: torch.Tensor,
        grid_errors: torch.Tensor,
    ) -> torch.Tensor:
        size = candidates.shape[-1]
        reference = F.interpolate(
            self.reference_projection(reference_features),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        )
        values = candidates.float()
        base = values[:, :1]
        deltas = values[:, 1:] - base
        edges = torch.stack(
            [self._edge(values[:, index]) for index in range(self.candidate_count)],
            dim=1,
        )
        grids = grid_errors[:, :, None, None].expand(-1, -1, size, size)
        features = torch.cat(
            (
                reference,
                values.flatten(1, 2) / 127.5 - 1.0,
                deltas.flatten(1, 2) / 32.0,
                edges,
                grids,
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        pooled = hidden.mean(dim=(2, 3))
        return self.output(torch.cat((pooled, grid_errors), dim=1))


class CoupledCascadeRenderer128(nn.Module):
    """Frozen v2.6 with coherent lower-scale routing and causal reconditioning."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        projection_channels: int = 12,
        feature_channels: int = 48,
        decoder_blocks: int = 2,
        threshold32: float = 1.0e9,
        threshold64: float = 1.0e9,
        threshold128: float = 1.0e9,
        grid_threshold32: float = 1.0e9,
        grid_threshold64: float = 1.0e9,
        grid_threshold128: float = 1.0e9,
    ) -> None:
        super().__init__()
        self.base_renderer = PixelArtRefinementRenderer128.from_config(base_renderer_config)
        common = {
            "reference_channels": reference_channels,
            "projection_channels": projection_channels,
            "feature_channels": feature_channels,
            "decoder_blocks": decoder_blocks,
        }
        self.utility32 = ScaleUtilityHead(3, **common)
        self.utility64 = ScaleUtilityHead(4, **common)
        self.utility128 = ScaleUtilityHead(4, **common)
        self.threshold32 = float(threshold32)
        self.threshold64 = float(threshold64)
        self.threshold128 = float(threshold128)
        self.grid_threshold32 = float(grid_threshold32)
        self.grid_threshold64 = float(grid_threshold64)
        self.grid_threshold128 = float(grid_threshold128)
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> CoupledCascadeRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v27 requires base_renderer")
        return cls(
            base_renderer_config=base,
            reference_channels=int(config.get("reference_channels", 96)),
            projection_channels=int(config.get("projection_channels", 12)),
            feature_channels=int(config.get("feature_channels", 48)),
            decoder_blocks=int(config.get("decoder_blocks", 2)),
            threshold32=float(config.get("threshold32", 1.0e9)),
            threshold64=float(config.get("threshold64", 1.0e9)),
            threshold128=float(config.get("threshold128", 1.0e9)),
            grid_threshold32=float(config.get("grid_threshold32", 1.0e9)),
            grid_threshold64=float(config.get("grid_threshold64", 1.0e9)),
            grid_threshold128=float(config.get("grid_threshold128", 1.0e9)),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> CoupledCascadeRenderer128:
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
    def _decode_reference(reference: torch.Tensor, resolution: int, mode: str) -> torch.Tensor:
        if mode == "area":
            reduced = F.interpolate(reference, size=(resolution, resolution), mode="area")
        else:
            reduced = F.interpolate(reference, size=(resolution, resolution), mode="nearest-exact")
        rgb = ((reduced[:, :3] + 1.0) * 127.5).round().clamp(0, 255).long()
        alpha = (
            (reduced[:, 3] >= 0.5).long()
            if reduced.shape[1] >= 4
            else torch.ones_like(rgb[:, 0])
        )
        return torch.cat((rgb * alpha[:, None], alpha[:, None]), dim=1)

    @staticmethod
    def _gather(candidates: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        return candidates.gather(
            1,
            choice[:, None, None, None, None].expand(
                -1, 1, candidates.shape[2], candidates.shape[3], candidates.shape[4]
            ),
        )[:, 0]

    @staticmethod
    def _select(
        candidates: torch.Tensor,
        gains: torch.Tensor,
        threshold: float,
        admission: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        best_gain, proposal = gains.max(dim=1)
        accepted = (best_gain >= float(threshold)) & admission
        choice = torch.where(accepted, proposal + 1, torch.zeros_like(proposal))
        selected = CoupledCascadeRenderer128._gather(candidates, choice)
        return selected, choice, best_gain, accepted

    @staticmethod
    def _hierarchy_candidate(base: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
        resolution = base.shape[-1]
        lower_size = lower.shape[-1]
        rgb = lower[:, :3].float()
        padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
        options = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = padded[:, :, 1 + dy : 1 + dy + lower_size, 1 + dx : 1 + dx + lower_size]
                options.append(
                    F.interpolate(
                        shifted, size=(resolution, resolution), mode="nearest"
                    )
                )
        palette = torch.stack(options, dim=1)
        distance = (palette - base[:, None, :3].float()).abs().mean(dim=2)
        choice = distance.argmin(dim=1)
        selected_rgb = palette.gather(
            1, choice[:, None, None].expand(-1, 1, 3, resolution, resolution)
        )[:, 0].round().long()
        alpha = base[:, 3:4].long()
        return torch.cat((selected_rgb * alpha, alpha), dim=1)

    def forward(
        self,
        reference: torch.Tensor,
        *,
        threshold32: float | None = None,
        threshold64: float | None = None,
        threshold128: float | None = None,
        cascade_resolution: int = 128,
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution not in (32, 64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        with torch.no_grad():
            base = self.base_renderer(reference)
            nearest32 = self._decode_reference(reference, 32, "nearest")
            area32 = self._decode_reference(reference, 32, "area")
            candidates32 = torch.stack((base["selected32"], nearest32, area32), dim=1)
        gains32 = self.utility32(base["reference128"], candidates32, base["grid_errors_v25"])
        selected32, choice32, best32, accepted32 = self._select(
            candidates32,
            gains32,
            self.threshold32 if threshold32 is None else threshold32,
            base["grid_errors_v25"][:, 2] <= self.grid_threshold32,
        )
        outputs32 = {
            **base,
            "cascade_candidates32_v27": candidates32,
            "predicted_cascade_gain32_v27": gains32,
            "cascade_choice32_v27": choice32,
            "cascade_best_gain32_v27": best32,
            "cascade_accepted32_v27": accepted32,
            "base32_v27": base["selected32"],
            "selected32": selected32,
        }
        if cascade_resolution == 32:
            return outputs32

        with torch.no_grad():
            nearest64 = self._decode_reference(reference, 64, "nearest")
            area64 = self._decode_reference(reference, 64, "area")
            hierarchy64 = self._hierarchy_candidate(base["selected64"], selected32)
            candidates64 = torch.stack(
                (base["selected64"], nearest64, area64, hierarchy64), dim=1
            )
        gains64 = self.utility64(base["reference128"], candidates64, base["grid_errors_v25"])
        selected64, choice64, best64, accepted64 = self._select(
            candidates64,
            gains64,
            self.threshold64 if threshold64 is None else threshold64,
            base["grid_errors_v25"][:, 2] <= self.grid_threshold64,
        )
        outputs64 = {
            **outputs32,
            "cascade_candidates64_v27": candidates64,
            "predicted_cascade_gain64_v27": gains64,
            "cascade_choice64_v27": choice64,
            "cascade_best_gain64_v27": best64,
            "cascade_accepted64_v27": accepted64,
            "base64_v27": base["selected64"],
            "selected64": selected64,
        }
        if cascade_resolution == 64:
            return outputs64

        with torch.no_grad():
            base128 = self.base_renderer.decode128(base)
            nearest128 = self._decode_reference(reference, 128, "nearest")
            area128 = self._decode_reference(reference, 128, "area")
            hierarchy128 = self._hierarchy_candidate(base128, selected64)
            candidates128 = torch.stack(
                (base128, nearest128, area128, hierarchy128), dim=1
            )
        gains128 = self.utility128(base["reference128"], candidates128, base["grid_errors_v25"])
        selected128, choice128, best128, accepted128 = self._select(
            candidates128,
            gains128,
            self.threshold128 if threshold128 is None else threshold128,
            base["grid_errors_v25"][:, 2] <= self.grid_threshold128,
        )
        return {
            **outputs64,
            "cascade_candidates128_v27": candidates128,
            "predicted_cascade_gain128_v27": gains128,
            "cascade_choice128_v27": choice128,
            "cascade_best_gain128_v27": best128,
            "cascade_accepted128_v27": accepted128,
            "base128_v27": base128,
            "selected128_pixels_v27": selected128,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return outputs["selected128_pixels_v27"]

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        if resolution not in (32, 64, 128):
            raise ValueError("v2.7 supports 32px, 64px, and 128px output")
        outputs = self(reference, cascade_resolution=resolution)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        return self.decode128(outputs)
