"""v2.17 conservative neutral-tone colour guard for the 32px output."""

# The 64 px result guides a final colour check on the smallest sprite.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from .discrete_refinement64 import DiscreteRefinement64Renderer128


class NeutralChromaGuardRenderer128(DiscreteRefinement64Renderer128):
    """Remove unsupported chroma from source-neutral 32px blocks.

    The guard is deliberately output-only at 32px. The proven v2.13 64/128
    cascade continues to consume its original 32px condition, so a 32px fix
    cannot regress the higher-resolution outputs.
    """

    def __init__(
        self,
        *,
        neutral_min_texture_fraction32: float = 0.5,
        feedback_neutral_max_chroma64: float = 12.0,
        feedback_neutral_min_luma64: float = 120.0,
        feedback_neutral_fraction64: float = 0.75,
        feedback_output_min_luma32: float = 220.0,
        feedback_output_min_chroma32: float = 18.0,
        feedback_output_max_chroma32: float = 25.0,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.neutral_min_texture_fraction32 = float(
            neutral_min_texture_fraction32
        )
        # These cutoffs describe the 64 px pixels allowed to guide a correction.
        self.feedback_neutral_max_chroma64 = float(feedback_neutral_max_chroma64)
        self.feedback_neutral_min_luma64 = float(feedback_neutral_min_luma64)
        self.feedback_neutral_fraction64 = float(feedback_neutral_fraction64)
        # Only a narrow range of tints in the smaller output qualifies.
        self.feedback_output_min_luma32 = float(feedback_output_min_luma32)
        self.feedback_output_min_chroma32 = float(feedback_output_min_chroma32)
        self.feedback_output_max_chroma32 = float(feedback_output_max_chroma32)

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> NeutralChromaGuardRenderer128:
        model = super().from_config(config)
        # DiscreteRefinement64Renderer128.from_config constructs ``cls`` and
        # therefore already returns this subclass with inherited parameters.
        if not isinstance(model, cls):  # pragma: no cover - defensive invariant
            raise TypeError("v2.17 factory returned the wrong renderer type")
        # Read the guard settings separately from the inherited cascade settings.
        model.neutral_min_texture_fraction32 = float(
            config.get("neutral_min_texture_fraction32", 0.5)
        )
        model.feedback_neutral_max_chroma64 = float(
            config.get("feedback_neutral_max_chroma64", 12.0)
        )
        model.feedback_neutral_min_luma64 = float(
            config.get("feedback_neutral_min_luma64", 120.0)
        )
        model.feedback_neutral_fraction64 = float(
            config.get("feedback_neutral_fraction64", 0.75)
        )
        model.feedback_output_min_luma32 = float(
            config.get("feedback_output_min_luma32", 220.0)
        )
        model.feedback_output_min_chroma32 = float(
            config.get("feedback_output_min_chroma32", 18.0)
        )
        model.feedback_output_max_chroma32 = float(
            config.get("feedback_output_max_chroma32", 25.0)
        )
        return model

    @staticmethod
    def feedback_guard(
        output32: torch.Tensor,
        output64: torch.Tensor,
        *,
        neutral_max_chroma: float,
        neutral_min_luma: float,
        neutral_fraction: float,
        output_min_luma: float,
        output_min_chroma: float,
        output_max_chroma: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb64 = output64[:, :3].float()
        alpha64 = output64[:, 3].bool()
        # Each 32 px pixel lines up with four pixels from the 64 px render.
        blocks_rgb = F.pixel_unshuffle(rgb64, 2).view(
            rgb64.shape[0], 3, 4, 32, 32
        )
        # Group the mask in the same order as the four colour samples.
        blocks_alpha = F.pixel_unshuffle(alpha64[:, None].float(), 2).bool()
        pixel_luma = blocks_rgb.mean(dim=1)
        pixel_chroma = blocks_rgb.amax(dim=1) - blocks_rgb.amin(dim=1)
        # Exclude dark and transparent samples from the colour estimate.
        neutral = (
            blocks_alpha
            & (pixel_chroma <= neutral_max_chroma)
            & (pixel_luma >= neutral_min_luma)
        )
        # Measure agreement over the whole block, including missing pixels.
        fraction = neutral.float().mean(dim=1)
        # Clamp the count so blocks with no neutral pixels are safe to divide by.
        count = neutral.float().sum(dim=1, keepdim=True).clamp_min(1)
        # Average only the samples that passed the neutral-colour test.
        guide_rgb = (blocks_rgb * neutral[:, None].float()).sum(dim=2) / count
        # Subtract the guide's mean so it supplies tint without setting brightness.
        guide_offset = guide_rgb - guide_rgb.mean(dim=1, keepdim=True)

        output_rgb = output32[:, :3].float()
        output_luma = output_rgb.mean(dim=1)
        # Use the spread between channels to measure the strength of the tint.
        output_chroma = output_rgb.amax(dim=1) - output_rgb.amin(dim=1)
        # Shift the guide tint to the brightness of the smaller pixel.
        corrected = (output_luma[:, None] + guide_offset).round().clamp(0, 255).long()
        eligible = (
            output32[:, 3].bool()
            & (fraction >= neutral_fraction)
            & (output_luma >= output_min_luma)
            & (output_chroma >= output_min_chroma)
            & (output_chroma <= output_max_chroma)
        )
        # Leave the original RGB in place wherever the evidence is weak.
        selected_rgb = torch.where(eligible[:, None], corrected, output32[:, :3])
        selected = torch.cat((selected_rgb * output32[:, 3:4], output32[:, 3:4]), dim=1)
        return selected, eligible, fraction

    @staticmethod
    def texture_fraction32(reference: torch.Tensor) -> torch.Tensor:
        rgb = (reference[:, :3].float() + 1.0) * 127.5
        alpha = reference[:, 3:4] > 0.5
        # Look for source detail along both axes before pooling into cells.
        horizontal = F.pad(
            (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=1, keepdim=True),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=1, keepdim=True),
            (0, 0, 1, 0),
        )
        # Count visible edges only when estimating the local texture.
        textured = (torch.maximum(horizontal, vertical) >= 1.5) & alpha
        return F.avg_pool2d(textured.float(), 32, 32)[:, 0]

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        # Even a 32 px request needs the 64 px result for the colour check.
        internal_resolution = 64 if cascade_resolution == 32 else cascade_resolution
        outputs = super().forward(reference, cascade_resolution=internal_resolution)
        # Keep the original prediction available for comparison.
        base32 = outputs["selected32"]
        proposed32, eligible, fraction = self.feedback_guard(
            base32,
            outputs["selected64"],
            neutral_max_chroma=self.feedback_neutral_max_chroma64,
            neutral_min_luma=self.feedback_neutral_min_luma64,
            neutral_fraction=self.feedback_neutral_fraction64,
            output_min_luma=self.feedback_output_min_luma32,
            output_min_chroma=self.feedback_output_min_chroma32,
            output_max_chroma=self.feedback_output_max_chroma32,
        )
        texture_fraction = self.texture_fraction32(reference)
        # Skip corrections where the original reference lacks local texture.
        eligible = eligible & (
            texture_fraction >= self.neutral_min_texture_fraction32
        )
        # Apply the correction after the larger renders have been computed.
        selected32 = torch.where(eligible[:, None], proposed32, base32)
        return {
            **outputs,
            "base32_v217": base32,
            "neutral_fraction32_v217": fraction,
            "texture_fraction32_v217": texture_fraction,
            "neutral_guard_pixel32_v217": eligible,
            "neutral_guarded32_v217": eligible.flatten(1).any(dim=1),
            "selected32": selected32,
        }
