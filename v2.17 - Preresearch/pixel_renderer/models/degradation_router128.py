"""v2.8 degradation-aware 32px routing with causal downstream recomputation."""

# When the 32 px choice changes, rebuild the larger outputs from that choice.

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .coupled_cascade128 import CoupledCascadeRenderer128
from .detail_encoder import ResidualBlock
from .spatial import colour_edges


class DegradationUtilityHead32(nn.Module):
    """Candidate-specific utility and uncertainty from render and degradation cues."""

    candidate_count = 5
    signature_channels = 22

    def __init__(
        self,
        reference_channels: int = 96,
        projection_channels: int = 12,
        signature_projection_channels: int = 16,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        # Project the source measurements into the same grid as the image features.
        self.signature_projection = nn.Sequential(
            nn.Linear(self.signature_channels, signature_projection_channels),
            nn.SiLU(),
            nn.Linear(signature_projection_channels, signature_projection_channels),
            nn.SiLU(),
        )
        input_channels = (
            projection_channels
            + signature_projection_channels
            + 4 * self.candidate_count
            + 4 * (self.candidate_count - 1)
            + self.candidate_count
        )
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[ResidualBlock(feature_channels, feature_channels) for _ in range(decoder_blocks)]
        )
        # Predict expected gain and uncertainty with separate weights.
        self.utility_output = nn.Linear(
            feature_channels + signature_projection_channels,
            self.candidate_count - 1,
        )
        self.log_variance_output = nn.Linear(
            feature_channels + signature_projection_channels,
            self.candidate_count - 1,
        )
        nn.init.zeros_(self.utility_output.weight)
        nn.init.constant_(self.utility_output.bias, -1.0)
        nn.init.zeros_(self.log_variance_output.weight)
        nn.init.zeros_(self.log_variance_output.bias)

    def forward(
        self,
        reference_features: torch.Tensor,
        candidates: torch.Tensor,
        signature: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        projected_reference = F.interpolate(
            self.reference_projection(reference_features),
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )
        projected_signature = self.signature_projection(signature)
        # Share the image-level signature across the spatial grid.
        signature_map = projected_signature[:, :, None, None].expand(-1, -1, 32, 32)
        values = candidates.float()
        # Use the first candidate as the reference for every difference.
        deltas = values[:, 1:] - values[:, :1]
        edges = torch.stack(
            [colour_edges(values[:, index]) for index in range(self.candidate_count)],
            dim=1,
        )
        features = torch.cat(
            (
                projected_reference,
                signature_map,
                values.flatten(1, 2) / 127.5 - 1.0,
                deltas.flatten(1, 2) / 32.0,
                edges,
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        # Summarise each feature map before making an image-wide decision.
        pooled = torch.cat((hidden.mean(dim=(2, 3)), projected_signature), dim=1)
        utility = self.utility_output(pooled)
        log_variance = self.log_variance_output(pooled).clamp(-4.0, 4.0)
        return {
            "predicted_utility32_v28": utility,
            "predicted_log_variance32_v28": log_variance,
            "degradation_hidden32_v28": hidden,
        }


class DegradationAwareRenderer128(nn.Module):
    """Frozen v2.7 plus uncertainty-aware 32px routing and causal recomputation."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        projection_channels: int = 12,
        signature_projection_channels: int = 16,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        candidate_thresholds32: Sequence[float] = (1.0e9, 1.0e9, 1.0e9, 1.0e9),
        uncertainty_penalty: float = 1.0,
        grid_threshold32: float = 1.0e9,
    ) -> None:
        super().__init__()
        # Every alternative needs its own minimum gain.
        if len(candidate_thresholds32) != 4:
            raise ValueError("candidate_thresholds32 must contain four values")
        self.base_renderer = CoupledCascadeRenderer128.from_config(base_renderer_config)
        self.utility_head32 = DegradationUtilityHead32(
            reference_channels=reference_channels,
            projection_channels=projection_channels,
            signature_projection_channels=signature_projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
        )
        self.candidate_thresholds32 = tuple(float(value) for value in candidate_thresholds32)
        self.uncertainty_penalty = float(uncertainty_penalty)
        self.grid_threshold32 = float(grid_threshold32)
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DegradationAwareRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v28 requires base_renderer")
        raw_thresholds = config.get("candidate_thresholds32", [1.0e9] * 4)
        if not isinstance(raw_thresholds, Sequence):
            raise TypeError("candidate_thresholds32 must be a sequence")
        return cls(
            base_renderer_config=base,
            reference_channels=int(config.get("reference_channels", 96)),
            projection_channels=int(config.get("projection_channels", 12)),
            signature_projection_channels=int(
                config.get("signature_projection_channels", 16)
            ),
            feature_channels=int(config.get("feature_channels", 48)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            candidate_thresholds32=[float(value) for value in raw_thresholds],
            uncertainty_penalty=float(config.get("uncertainty_penalty", 1.0)),
            grid_threshold32=float(config.get("grid_threshold32", 1.0e9)),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def degradation_signature(
        reference: torch.Tensor, grid_errors: torch.Tensor
    ) -> torch.Tensor:
        # Measure how much detail survives a trip through smaller grids.
        thumbnail = F.interpolate(reference.float(), size=(256, 256), mode="area")
        errors = []
        # Try several grids and filters to see which best reconstructs the input.
        for resolution in (32, 64, 128):
            for mode in ("nearest-exact", "area", "bilinear", "bicubic"):
                if mode in ("bilinear", "bicubic"):
                    reduced = F.interpolate(
                        thumbnail,
                        size=(resolution, resolution),
                        mode=mode,
                        align_corners=False,
                    )
                else:
                    reduced = F.interpolate(
                        thumbnail, size=(resolution, resolution), mode=mode
                    )
                # Bring the reduced view back to a common size before comparing errors.
                reconstructed = F.interpolate(
                    reduced, size=(256, 256), mode="nearest-exact"
                )
                errors.append((thumbnail - reconstructed).abs().mean(dim=(1, 2, 3)))
        rgb = thumbnail[:, :3]
        horizontal = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs()
        vertical = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs()
        # Add directional detail measurements to the resize errors.
        global_features = (
            horizontal.mean(dim=(1, 2, 3)),
            horizontal.std(dim=(1, 2, 3)),
            vertical.mean(dim=(1, 2, 3)),
            vertical.std(dim=(1, 2, 3)),
            rgb.std(dim=(1, 2, 3)),
            thumbnail[:, 3].mean(dim=(1, 2)),
            thumbnail[:, 3].std(dim=(1, 2)),
        )
        return torch.cat(
            (grid_errors.float(), torch.stack(errors, dim=1), torch.stack(global_features, dim=1)),
            dim=1,
        )

    @staticmethod
    def _with_base_alpha(rgb: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        alpha = base[:, 3:4].long()
        return torch.cat((rgb[:, :3].round().clamp(0, 255).long() * alpha, alpha), dim=1)

    @staticmethod
    def _local_projection(source: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        rgb = source[:, :3].float()
        # Repeat border pixels when looking up neighbours at the edge.
        padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
        options = torch.stack(
            [
                padded[:, :, 1 + dy : 33 + dy, 1 + dx : 33 + dx]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ],
            dim=1,
        )
        # Pick an existing local colour to approximate the target.
        distance = (options - guide[:, None, :3].float()).abs().mean(dim=2)
        choice = distance.argmin(dim=1)
        selected = options.gather(
            1, choice[:, None, None].expand(-1, 1, 3, 32, 32)
        )[:, 0]
        return DegradationAwareRenderer128._with_base_alpha(selected, source)

    def _candidates32(
        self, reference: torch.Tensor, base32: torch.Tensor
    ) -> torch.Tensor:
        nearest = self.base_renderer._decode_reference(reference, 32, "nearest")
        area = self.base_renderer._decode_reference(reference, 32, "area")
        # Give both resize candidates the base silhouette so only colour varies.
        nearest = self._with_base_alpha(nearest, base32)
        area = self._with_base_alpha(area, base32)
        phase_medoid = self._local_projection(nearest, area)
        base_palette = self._local_projection(base32, area)
        return torch.stack((base32, nearest, area, phase_medoid, base_palette), dim=1)

    def _select32(
        self, candidates: torch.Tensor, score: torch.Tensor, grid_error: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Match each alternative to its threshold in checkpoint order.
        thresholds = torch.tensor(
            self.candidate_thresholds32, device=score.device, dtype=score.dtype
        )
        eligible = score >= thresholds[None]
        eligible = eligible & (grid_error[:, None] <= self.grid_threshold32)
        # Mask out ineligible routes before ranking the remaining proposals.
        guarded = torch.where(eligible, score, torch.full_like(score, -1.0e9))
        _best, proposal = guarded.max(dim=1)
        # If every proposal was masked out, keep the base.
        accepted = eligible.any(dim=1)
        # Keep the base wherever the winning proposal fails the threshold.
        choice = torch.where(accepted, proposal + 1, torch.zeros_like(proposal))
        return self.base_renderer._gather(candidates, choice), choice, accepted

    def _recompute64(
        self,
        reference: torch.Tensor,
        base: Mapping[str, torch.Tensor],
        selected32: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        nearest = self.base_renderer._decode_reference(reference, 64, "nearest")
        area = self.base_renderer._decode_reference(reference, 64, "area")
        # Build the hierarchy candidate from the updated 32 px choice.
        hierarchy = self.base_renderer._hierarchy_candidate(base["base64_v27"], selected32)
        candidates = torch.stack((base["base64_v27"], nearest, area, hierarchy), dim=1)
        # Reuse the original scoring head with the new set of candidates.
        gains = self.base_renderer.utility64(
            base["reference128"], candidates, base["grid_errors_v25"]
        )
        selected, choice, best, accepted = self.base_renderer._select(
            candidates,
            gains,
            self.base_renderer.threshold64,
            base["grid_errors_v25"][:, 2] <= self.base_renderer.grid_threshold64,
        )
        return selected, {
            "cascade_candidates64_v28": candidates,
            "predicted_cascade_gain64_v28": gains,
            "cascade_choice64_v28": choice,
            "cascade_best_gain64_v28": best,
            "cascade_accepted64_v28": accepted,
        }

    def _recompute128(
        self,
        reference: torch.Tensor,
        base: Mapping[str, torch.Tensor],
        selected64: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        nearest = self.base_renderer._decode_reference(reference, 128, "nearest")
        area = self.base_renderer._decode_reference(reference, 128, "area")
        # The revised 64 px selection supplies colours for the last stage.
        hierarchy = self.base_renderer._hierarchy_candidate(base["base128_v27"], selected64)
        candidates = torch.stack((base["base128_v27"], nearest, area, hierarchy), dim=1)
        gains = self.base_renderer.utility128(
            base["reference128"], candidates, base["grid_errors_v25"]
        )
        selected, choice, best, accepted = self.base_renderer._select(
            candidates,
            gains,
            self.base_renderer.threshold128,
            base["grid_errors_v25"][:, 2] <= self.base_renderer.grid_threshold128,
        )
        return selected, {
            "cascade_candidates128_v28": candidates,
            "predicted_cascade_gain128_v28": gains,
            "cascade_choice128_v28": choice,
            "cascade_best_gain128_v28": best,
            "cascade_accepted128_v28": accepted,
        }

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution not in (32, 64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        with torch.no_grad():
            base = self.base_renderer(reference, cascade_resolution=cascade_resolution)
            candidates32 = self._candidates32(reference, base["selected32"])
            # Compute the source signature once for all the 32 px options.
            signature = self.degradation_signature(reference, base["grid_errors_v25"])
        utility = self.utility_head32(base["reference128"], candidates32, signature)
        # Convert log variance to standard deviation before penalising uncertain edits.
        uncertainty = utility["predicted_log_variance32_v28"].mul(0.5).exp()
        score = utility["predicted_utility32_v28"] - self.uncertainty_penalty * uncertainty
        selected32, choice32, accepted32 = self._select32(
            candidates32, score, base["grid_errors_v25"][:, 2]
        )
        outputs32 = {
            **base,
            **utility,
            "degradation_signature_v28": signature,
            "admission_score32_v28": score,
            "candidates32_v28": candidates32,
            "choice32_v28": choice32,
            "accepted32_v28": accepted32,
            "base32_v28": base["selected32"],
            "selected32": selected32,
        }
        if cascade_resolution == 32:
            return outputs32
        with torch.no_grad():
            # Only rebuild the larger grids when the caller requested them.
            selected64, cascade64 = self._recompute64(reference, base, selected32)
        outputs64 = {
            **outputs32,
            **cascade64,
            "base64_v28": base["base64_v27"],
            "selected64": selected64,
        }
        if cascade_resolution == 64:
            return outputs64
        with torch.no_grad():
            selected128, cascade128 = self._recompute128(reference, base, selected64)
        return {
            **outputs64,
            **cascade128,
            "base128_v28": base["base128_v27"],
            "selected128_pixels_v28": selected128,
        }
