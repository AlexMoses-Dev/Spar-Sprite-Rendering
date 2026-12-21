"""v2.13 discrete 2x2-cell refinement of promoted v2.12 64px output."""

# Each accepted patch comes from one candidate and must pass a local palette check.

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import ResidualBlock
from .flattened_trust_palette32 import FlattenedTrustPaletteRenderer128


class DiscreteCellSelector64(nn.Module):
    """Predict a source plus candidate-specific utility and risk per 2x2 cell."""

    source_count = 5

    def __init__(
        self,
        reference_channels: int = 96,
        projection_channels: int = 16,
        feature_channels: int = 64,
        decoder_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        input_channels = (
            projection_channels
            + self.source_count * 16
            + (self.source_count - 1) * 16
            + 4
            + self.source_count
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
        # Score source identity separately from the expected gain of an edit.
        self.source_output = nn.Conv2d(feature_channels, self.source_count, 1)
        self.utility_output = nn.Conv2d(feature_channels, self.source_count - 1, 1)
        self.classification_output = nn.Conv2d(
            feature_channels, self.source_count - 1, 1
        )
        self.log_variance_output = nn.Conv2d(
            feature_channels, self.source_count - 1, 1
        )
        nn.init.zeros_(self.source_output.weight)
        nn.init.zeros_(self.source_output.bias)
        nn.init.constant_(self.source_output.bias[:1], 2.0)
        nn.init.zeros_(self.utility_output.weight)
        nn.init.constant_(self.utility_output.bias, -1.0)
        nn.init.zeros_(self.classification_output.weight)
        nn.init.constant_(self.classification_output.bias, -2.0)
        nn.init.zeros_(self.log_variance_output.weight)
        nn.init.zeros_(self.log_variance_output.bias)

    @staticmethod
    def _edges(candidates: torch.Tensor) -> torch.Tensor:
        rgb = candidates[:, :, :3].float() / 255.0
        horizontal = F.pad(
            (rgb[:, :, :, :, 1:] - rgb[:, :, :, :, :-1]).abs().mean(dim=2),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (rgb[:, :, :, 1:, :] - rgb[:, :, :, :-1, :]).abs().mean(dim=2),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self,
        reference_features: torch.Tensor,
        selected32: torch.Tensor,
        candidates64: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Align the reference with the grid of 2 by 2 cells.
        reference = F.interpolate(
            self.reference_projection(reference_features),
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )
        values = candidates64.float()
        base = values[:, :1]
        # Group each 2 by 2 patch into one feature vector for the selector.
        candidate_cells = F.pixel_unshuffle(
            values.flatten(1, 2) / 127.5 - 1.0, 2
        )
        # Pack the colour differences in the same order as the candidate pixels.
        delta_cells = F.pixel_unshuffle(
            (values[:, 1:] - base).flatten(1, 2) / 32.0, 2
        )
        edges = F.avg_pool2d(self._edges(candidates64), 2, 2)
        features = torch.cat(
            (
                reference,
                candidate_cells,
                delta_cells,
                selected32.float() / 127.5 - 1.0,
                edges,
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        return {
            "source_logits64_v213": self.source_output(hidden),
            "predicted_utility64_v213": self.utility_output(hidden),
            "acceptance_logits64_v213": self.classification_output(hidden),
            "predicted_log_variance64_v213": self.log_variance_output(hidden).clamp(
                -4.0, 4.0
            ),
            "selector_hidden64_v213": hidden,
        }


class DiscreteRefinement64Renderer128(FlattenedTrustPaletteRenderer128):
    """Promoted v2.12 plus guarded categorical 64px cell refinement."""

    def __init__(
        self,
        *,
        refinement_reference_channels: int = 96,
        refinement_projection_channels: int = 16,
        refinement_feature_channels: int = 64,
        refinement_decoder_blocks: int = 3,
        admission_threshold64: float = 1.0e9,
        admission_thresholds64: Sequence[float] | None = None,
        uncertainty_penalty64: float = 1.0,
        classification_score_weight64: float = 0.25,
        source_logit_score_weight64: float = 0.25,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.refinement_head64 = DiscreteCellSelector64(
            reference_channels=refinement_reference_channels,
            projection_channels=refinement_projection_channels,
            feature_channels=refinement_feature_channels,
            decoder_blocks=refinement_decoder_blocks,
        )
        self.admission_threshold64 = float(admission_threshold64)
        thresholds = admission_thresholds64 or [admission_threshold64] * 4
        # Each alternative has a cutoff learned for that source.
        if len(thresholds) != self.refinement_head64.source_count - 1:
            raise ValueError("admission_thresholds64 must contain four values")
        self.register_buffer(
            "admission_thresholds64",
            # Non-persistent configuration buffer must remain concrete when a
            # checkpoint model is constructed on the meta device.
            torch.tensor(tuple(map(float, thresholds)), device="cpu"),
            persistent=False,
        )
        self.uncertainty_penalty64 = float(uncertainty_penalty64)
        self.classification_score_weight64 = float(classification_score_weight64)
        self.source_logit_score_weight64 = float(source_logit_score_weight64)

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> DiscreteRefinement64Renderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v213 requires base_renderer")
        return cls(
            base_renderer_config=base,
            reference_channels=int(config.get("reference_channels", 96)),
            projection_channels=int(config.get("projection_channels", 32)),
            feature_channels=int(config.get("feature_channels", 96)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            palette_slots=int(config.get("palette_slots", 96)),
            palette_query_channels=int(config.get("palette_query_channels", 32)),
            palette_offset_limit=float(config.get("palette_offset_limit", 24.0)),
            assignment_temperature=float(config.get("assignment_temperature", 0.7)),
            assignment_distance_scale=float(
                config.get("assignment_distance_scale", 12.0)
            ),
            max_channel_delta32=float(config.get("max_channel_delta32", 8.0)),
            min_channel_delta32=float(config.get("min_channel_delta32", 0.0)),
            signature_index32=int(config.get("signature_index32", 21)),
            signature_max32=float(config.get("signature_max32", 0.45631582)),
            refinement_reference_channels=int(
                config.get("refinement_reference_channels", 96)
            ),
            refinement_projection_channels=int(
                config.get("refinement_projection_channels", 16)
            ),
            refinement_feature_channels=int(
                config.get("refinement_feature_channels", 64)
            ),
            refinement_decoder_blocks=int(
                config.get("refinement_decoder_blocks", 3)
            ),
            admission_threshold64=float(config.get("admission_threshold64", 1.0e9)),
            admission_thresholds64=(
                tuple(map(float, values))
                if isinstance(
                    values := config.get("admission_thresholds64"),
                    Sequence,
                )
                else None
            ),
            uncertainty_penalty64=float(config.get("uncertainty_penalty64", 1.0)),
            classification_score_weight64=float(
                config.get("classification_score_weight64", 0.25)
            ),
            source_logit_score_weight64=float(
                config.get("source_logit_score_weight64", 0.25)
            ),
        )

    @staticmethod
    def _local_medoid(source: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        rgb = source[:, :3].float()
        height, width = rgb.shape[-2:]
        padded = F.pad(rgb, (1, 1, 1, 1), mode="replicate")
        # Gather a neighbourhood around each 64 px pixel.
        options = torch.stack(
            [
                padded[:, :, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ],
            dim=1,
        )
        # Choose a colour already present in the neighbourhood.
        distance = (options - guide[:, None, :3].float()).abs().mean(dim=2)
        choice = distance.argmin(dim=1)
        selected = options.gather(
            1, choice[:, None, None].expand(-1, 1, 3, height, width)
        )[:, 0]
        alpha = source[:, 3:4].long()
        return torch.cat((selected.round().long() * alpha, alpha), dim=1)

    @staticmethod
    def _gather_cells(candidates: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
        # Copy each source index to all four pixels in its cell.
        pixel_choice = F.interpolate(
            choice[:, None].float(), size=(64, 64), mode="nearest"
        ).long()
        return candidates.gather(
            1,
            pixel_choice[:, :, None].expand(-1, -1, 4, -1, -1),
        )[:, 0]

    @staticmethod
    def _local_palette_safe(
        base: torch.Tensor, proposal: torch.Tensor
    ) -> torch.Tensor:
        """Require every proposed visible colour to exist in the base palette."""
        base_rgb = base[:, :3].long()
        proposal_rgb = proposal[:, :3].long()
        # Pack the RGB channels into one integer for exact colour comparisons.
        base_codes = (
            (base_rgb[:, 0] << 16) + (base_rgb[:, 1] << 8) + base_rgb[:, 2]
        ).flatten(1)
        proposal_codes = (
            (proposal_rgb[:, 0] << 16)
            + (proposal_rgb[:, 1] << 8)
            + proposal_rgb[:, 2]
        )
        # Sort once so every proposed colour can use a binary search.
        sorted_codes = base_codes.sort(dim=1).values
        flat_proposal = proposal_codes.flatten(1)
        # Search for the insertion point, then check for an exact match.
        index = torch.searchsorted(sorted_codes, flat_proposal).clamp_max(
            sorted_codes.shape[1] - 1
        )
        safe_pixel = sorted_codes.gather(1, index).eq(flat_proposal).view_as(
            proposal_codes
        )
        # Invisible pixels cannot add a visible colour to the palette.
        safe_pixel = safe_pixel | ~proposal[:, 3].bool()
        # A cell passes only when all four pixels pass.
        safe_count = F.avg_pool2d(safe_pixel[:, None].float(), 2, 2)[:, 0]
        return safe_count == 1.0

    def _refine64(
        self, base: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        cascade = base["cascade_candidates64_v28"]
        base64 = base["selected64"]
        nearest = cascade[:, 1]
        area = cascade[:, 2]
        hierarchy = cascade[:, 3]
        medoid = self._local_medoid(base64, area)
        # The selector expects these five sources in checkpoint order.
        candidates = torch.stack((base64, nearest, area, hierarchy, medoid), dim=1)
        predicted = self.refinement_head64(
            base["reference128"], base["selected32"], candidates
        )
        utility = predicted["predicted_utility64_v213"]
        uncertainty = predicted["predicted_log_variance64_v213"].mul(0.5).exp()
        # Lower the score when the predicted benefit is uncertain.
        scores = (
            utility
            - self.uncertainty_penalty64 * uncertainty
            + self.classification_score_weight64
            * predicted["acceptance_logits64_v213"]
            + self.source_logit_score_weight64
            * predicted["source_logits64_v213"][:, 1:]
        )
        candidate_palette_safe = torch.stack(
            [
                self._local_palette_safe(base64, candidates[:, source])
                for source in range(1, self.refinement_head64.source_count)
            ],
            dim=1,
        )
        # Rule out patches that introduce colours outside the local palette.
        safe_scores = scores.masked_fill(~candidate_palette_safe, -1.0e9)
        selected_score, nonbase_choice = safe_scores.max(dim=1)
        # Account for the base slot omitted from the alternative scores.
        choice = nonbase_choice + 1
        proposal = self._gather_cells(candidates, choice)
        # Look up the threshold for the winning source in each cell.
        selected_threshold = self.admission_thresholds64.to(scores).gather(
            0, (choice - 1).clamp_min(0).flatten()
        ).view_as(choice)
        palette_safe = candidate_palette_safe.gather(
            1, nonbase_choice[:, None]
        )[:, 0]
        accepted_cell = (
            palette_safe & (selected_score >= selected_threshold)
        )
        # Expand the cell decision so the whole patch uses the same source.
        accepted = F.interpolate(
            accepted_cell[:, None].float(), size=(64, 64), mode="nearest"
        ).bool()
        # Replace whole cells only after both checks pass.
        selected = torch.where(accepted, proposal, base64)
        return {
            **predicted,
            "candidates64_v213": candidates,
            "proposal_choice64_v213": choice,
            "refinement_proposal64_v213": proposal,
            "admission_score64_v213": selected_score,
            "candidate_admission_scores64_v213": scores,
            "candidate_palette_safe64_v213": candidate_palette_safe,
            "admission_threshold64_v213": selected_threshold,
            "palette_safe_cell64_v213": palette_safe,
            "accepted_cell64_v213": accepted_cell,
            "accepted64_v213": accepted_cell.flatten(1).any(dim=1),
            "base64_v213": base64,
            "selected64": selected,
        }

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution == 32:
            return super().forward(reference, cascade_resolution=32)
        if cascade_resolution not in (64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        base = super().forward(reference, cascade_resolution=cascade_resolution)
        refinement = self._refine64(base)
        outputs64 = {**base, **refinement}
        if cascade_resolution == 64:
            return outputs64
        with torch.no_grad():
            # Rebuild the 128 px result using the newly selected 64 px image.
            selected128, cascade128 = self.base_renderer._recompute128(
                reference, base, refinement["selected64"]
            )
        return {
            **outputs64,
            **cascade128,
            "base128_v213": base["selected128_pixels_v212"],
            "selected128_pixels_v213": selected128,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return outputs["selected128_pixels_v213"]
