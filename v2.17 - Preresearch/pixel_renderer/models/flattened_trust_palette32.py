"""v2.12 flattened export of v2.11's promoted palette trust region."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .degradation_router128 import DegradationAwareRenderer128
from .structured_palette32 import StructuredPaletteHead32
from .trust_region_palette32 import TrustRegionPaletteRenderer128


class FlattenedTrustPaletteRenderer128(nn.Module):
    """Run v2.8, structured palette, and trust policy without nested wrappers."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        reference_channels: int = 96,
        projection_channels: int = 32,
        feature_channels: int = 96,
        decoder_blocks: int = 3,
        palette_slots: int = 96,
        palette_query_channels: int = 32,
        palette_offset_limit: float = 24.0,
        assignment_temperature: float = 0.7,
        assignment_distance_scale: float = 12.0,
        max_channel_delta32: float = 8.0,
        min_channel_delta32: float = 0.0,
        signature_index32: int = 21,
        signature_max32: float = 0.45631582,
    ) -> None:
        super().__init__()
        self.base_renderer = DegradationAwareRenderer128.from_config(
            base_renderer_config
        )
        self.structured_head32 = StructuredPaletteHead32(
            reference_channels=reference_channels,
            projection_channels=projection_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            palette_slots=palette_slots,
            palette_query_channels=palette_query_channels,
            palette_offset_limit=palette_offset_limit,
            assignment_temperature=assignment_temperature,
            assignment_distance_scale=assignment_distance_scale,
        )
        self.max_channel_delta32 = float(max_channel_delta32)
        self.min_channel_delta32 = float(min_channel_delta32)
        self.signature_index32 = int(signature_index32)
        self.signature_max32 = float(signature_max32)
        self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> FlattenedTrustPaletteRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v212 requires base_renderer")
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
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)
        self.structured_head32.eval()
        for parameter in self.structured_head32.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> FlattenedTrustPaletteRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.base_renderer.eval()
        self.structured_head32.eval()
        return self

    def _structured(
        self, reference: torch.Tensor, base: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        base32 = base["selected32"]
        nearest = self.base_renderer.base_renderer._decode_reference(
            reference, 32, "nearest"
        )
        area = self.base_renderer.base_renderer._decode_reference(
            reference, 32, "area"
        )
        nearest = self.base_renderer._with_base_alpha(nearest, base32)
        area = self.base_renderer._with_base_alpha(area, base32)
        return self.structured_head32(base["reference128"], base32, nearest, area)

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution not in (32, 64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        with torch.no_grad():
            base = self.base_renderer(
                reference, cascade_resolution=cascade_resolution
            )
            structured = self._structured(reference, base)
            candidate32, accepted = TrustRegionPaletteRenderer128.bounded_candidate(
                base["selected32"],
                structured["structured_candidate32_v210"],
                max_channel_delta=self.max_channel_delta32,
                min_channel_delta=self.min_channel_delta32,
            )
            eligible = TrustRegionPaletteRenderer128.signature_eligible(
                base["degradation_signature_v28"],
                index=self.signature_index32,
                maximum=self.signature_max32,
            )
            accepted = accepted & eligible[:, None, None]
            selected32 = torch.where(
                accepted[:, None], candidate32, base["selected32"]
            )
        outputs32 = {
            **base,
            **structured,
            "base32_v212": base["selected32"],
            "trust_region_candidate32_v212": selected32,
            "accepted_pixel32_v212": accepted,
            "signature_eligible32_v212": eligible,
            "accepted32_v212": accepted.flatten(1).any(dim=1),
            "selected32": selected32,
        }
        if cascade_resolution == 32:
            return outputs32
        with torch.no_grad():
            selected64, cascade64 = self.base_renderer._recompute64(
                reference, base, selected32
            )
        outputs64 = {
            **outputs32,
            **cascade64,
            "base64_v212": base["selected64"],
            "selected64": selected64,
        }
        if cascade_resolution == 64:
            return outputs64
        with torch.no_grad():
            selected128, cascade128 = self.base_renderer._recompute128(
                reference, base, selected64
            )
        return {
            **outputs64,
            **cascade128,
            "base128_v212": base["selected128_pixels_v28"],
            "selected128_pixels_v212": selected128,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return outputs["selected128_pixels_v212"]

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        outputs = self(reference, cascade_resolution=resolution)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        if resolution != 128:
            raise ValueError("v2.12 supports 32px, 64px, and 128px output")
        return self.decode128(outputs)
