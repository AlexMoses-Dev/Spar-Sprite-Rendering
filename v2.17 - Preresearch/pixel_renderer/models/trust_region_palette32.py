"""v2.11 bounded trust-region use of v2.10's structured palette proposal."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .structured_palette32 import StructuredPaletteRenderer128


class TrustRegionPaletteRenderer128(nn.Module):
    """Admit only small structured RGB edits over an exact v2.8 fallback."""

    max_resolution = 128
    reference_alpha = True

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        max_channel_delta32: float = 8.0,
        min_channel_delta32: float = 0.0,
        signature_index32: int = 21,
        signature_max32: float = 0.45631582,
    ) -> None:
        super().__init__()
        self.base_renderer = StructuredPaletteRenderer128.from_config(
            base_renderer_config
        )
        self.max_channel_delta32 = float(max_channel_delta32)
        self.min_channel_delta32 = float(min_channel_delta32)
        self.signature_index32 = int(signature_index32)
        self.signature_max32 = float(signature_max32)
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> TrustRegionPaletteRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v211 requires base_renderer")
        return cls(
            base_renderer_config=base,
            max_channel_delta32=float(config.get("max_channel_delta32", 8.0)),
            min_channel_delta32=float(config.get("min_channel_delta32", 0.0)),
            signature_index32=int(config.get("signature_index32", 21)),
            signature_max32=float(config.get("signature_max32", 0.45631582)),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> TrustRegionPaletteRenderer128:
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
    def bounded_candidate(
        base32: torch.Tensor,
        proposal32: torch.Tensor,
        *,
        max_channel_delta: float,
        min_channel_delta: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply non-zero proposal pixels inside a closed per-channel trust region."""
        delta = (proposal32[:, :3].float() - base32[:, :3].float()).abs().amax(dim=1)
        accepted = (
            (delta > min_channel_delta)
            & (delta <= max_channel_delta)
            & base32[:, 3].bool()
        )
        rgb = torch.where(
            accepted[:, None], proposal32[:, :3], base32[:, :3]
        )
        alpha = base32[:, 3:4]
        return torch.cat((rgb * alpha, alpha), dim=1), accepted

    @staticmethod
    def signature_eligible(
        signature: torch.Tensor, *, index: int, maximum: float
    ) -> torch.Tensor:
        if index < 0 or index >= signature.shape[1]:
            raise ValueError("signature index is outside the degradation signature")
        return signature[:, index] <= maximum

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution not in (32, 64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        with torch.no_grad():
            base = self.base_renderer(
                reference, cascade_resolution=cascade_resolution
            )
        base32 = base["base32_v210"]
        proposal32 = base["structured_candidate32_v210"]
        candidate32, accepted = self.bounded_candidate(
            base32,
            proposal32,
            max_channel_delta=self.max_channel_delta32,
            min_channel_delta=self.min_channel_delta32,
        )
        eligible = self.signature_eligible(
            base["degradation_signature_v28"],
            index=self.signature_index32,
            maximum=self.signature_max32,
        )
        accepted = accepted & eligible[:, None, None]
        selected32 = torch.where(accepted[:, None], candidate32, base32)
        outputs32 = {
            **base,
            "base32_v211": base32,
            "trust_region_candidate32_v211": selected32,
            "accepted_pixel32_v211": accepted,
            "signature_eligible32_v211": eligible,
            "accepted32_v211": accepted.flatten(1).any(dim=1),
            "selected32": selected32,
        }
        if cascade_resolution == 32:
            return outputs32
        with torch.no_grad():
            selected64, cascade64 = self.base_renderer.base_renderer._recompute64(
                reference, base, selected32
            )
        outputs64 = {
            **outputs32,
            **cascade64,
            "base64_v211": base["selected64"],
            "selected64": selected64,
        }
        if cascade_resolution == 64:
            return outputs64
        with torch.no_grad():
            selected128, cascade128 = self.base_renderer.base_renderer._recompute128(
                reference, base, selected64
            )
        return {
            **outputs64,
            **cascade128,
            "base128_v211": base["selected128_pixels_v210"],
            "selected128_pixels_v211": selected128,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return outputs["selected128_pixels_v211"]

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        outputs = self(reference, cascade_resolution=resolution)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        if resolution != 128:
            raise ValueError("v2.11 supports 32px, 64px, and 128px output")
        return self.decode128(outputs)
