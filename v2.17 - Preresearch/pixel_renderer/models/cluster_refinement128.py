"""v2.2 hierarchy-aware palette refinement for 128px output."""

# This stage uses palette clusters to refine the inherited 128 px render.

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .native_detail128 import NativeDetailRenderer128


class ClusterRefinementRenderer128(nn.Module):
    """Frozen v2.1 with guarded local palette consolidation."""

    max_resolution = 128

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        local_palette_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        self.base_renderer = NativeDetailRenderer128.from_config(
            base_renderer_config
        )
        self.local_palette_threshold = float(local_palette_threshold)
        if self.local_palette_threshold < 0.0:
            raise ValueError("local_palette_threshold must be non-negative")
        self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> ClusterRefinementRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v22 config requires base_renderer")
        return cls(
            base_renderer_config=base,
            local_palette_threshold=float(
                config.get("local_palette_threshold", 1.0)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _shift(value: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        # Replicate the border so a shift cannot wrap across the sprite.
        padded = F.pad(value.float(), (1, 1, 1, 1), mode="replicate")
        y = 1 + dy
        x = 1 + dx
        return padded[:, :, y : y + 64, x : x + 64]

    def _local_palette_snap(
        self, rgb128: torch.Tensor, pixels64: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidates = []
        # Collect the neighbouring colours around each output location.
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = self._shift(pixels64[:, :3], dy, dx)
                candidates.append(
                    F.interpolate(
                        shifted, size=(128, 128), mode="nearest"
                    )
                )
        palette = torch.stack(candidates, dim=1)
        # Compare each pixel with nearby palette colours using mean channel error.
        distance = (palette - rgb128[:, None].float()).abs().mean(dim=2)
        minimum, choice = distance.min(dim=1)
        # Gather all channels from the closest entry.
        chosen = palette.gather(
            1,
            choice[:, None, None].expand(-1, 1, 3, 128, 128),
        )[:, 0]
        # Keep the original colour if even the closest match is too far away.
        accepted = minimum <= self.local_palette_threshold
        output = torch.where(accepted[:, None], chosen, rgb128.float())
        return output, accepted

    def forward(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer(reference)
            refined_rgb, palette_accepted = self._local_palette_snap(
                base["selected128_rgb"], base["selected64"]
            )
        # The image-level check can veto the local colour changes.
        domain_accepted = base["accepted_route128_v21"]
        selected_rgb = torch.where(
            domain_accepted[:, None], refined_rgb, base["selected128_rgb"]
        )
        return {
            **base,
            "local_palette_accepted128_v22": (
                palette_accepted & domain_accepted
            ),
            "refined128_rgb_v22": refined_rgb,
            "selected128_rgb_v22": selected_rgb,
        }
