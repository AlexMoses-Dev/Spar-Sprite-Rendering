"""v1.10.1 inference-only consolidation of the guarded 32/64 stack."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .native_palette import NativePaletteRenderer64


class ConsolidatedRenderer64(nn.Module):
    """Preserve the active v1.10 path without its inactive safety heads.

    The v1.10 checkpoint always rejected its v1.9.1 proposal and 64px
    consistency correction on the held-out split. The v1.9 palette guard also
    rejected its native candidate. The native decoder itself remains because
    its features feed the active safe/area/nearest router.
    """

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        route_confidence_threshold: float = 0.50,
    ) -> None:
        super().__init__()
        self.base_renderer = NativePaletteRenderer64.from_config(
            base_renderer_config
        )
        self.route_confidence_threshold = float(
            route_confidence_threshold
        )
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> ConsolidatedRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "consolidated64_v1101 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            route_confidence_threshold=float(
                config.get("route_confidence_threshold", 0.50)
            ),
        )

    def train(self, mode: bool = True) -> ConsolidatedRenderer64:
        # This checkpoint is a frozen inference graph, not a training stage.
        super().train(False)
        return self

    def load_base_state(
        self, state: Mapping[str, torch.Tensor]
    ) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        self.eval()

    @staticmethod
    def _pixel_selection(selected_patch: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            selected_patch[:, None].float(),
            size=(32, 32),
            mode="nearest",
        )[:, 0].long()

    @staticmethod
    def _decode_rgb(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def forward32(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        base = self.base_renderer.forward32(reference)
        candidates = base["candidates32_rgb"].float().clone()
        # The v1.9 palette guard selected no edits. Candidate 3 therefore
        # aliases the safe candidate while retaining the trained route logits.
        candidates[:, 3] = candidates[:, 0]
        probability_patch = (
            base["native_route_logits_patch"].float().softmax(dim=1)
        )
        confidence, selected_patch = probability_patch.max(dim=1)
        selected_patch = torch.where(
            confidence >= self.route_confidence_threshold,
            selected_patch,
            torch.zeros_like(selected_patch),
        )
        selected = self._pixel_selection(selected_patch)
        gather = selected[:, None, None].expand(-1, 1, 3, -1, -1)
        selected_rgb = candidates.gather(1, gather).squeeze(1)
        return {
            **base,
            "candidates32_rgb": candidates,
            "native_route_probability_patch": probability_patch,
            "native_selected_candidate_patch": selected_patch,
            "native_selected_candidate": selected,
            "selected_rgb": selected_rgb,
        }

    def decode32(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    def _renderer64(self) -> nn.Module:
        # v1.10 intentionally conditions the stable v1.6 renderer directly.
        return (
            self.base_renderer.base_renderer.base_renderer.base_renderer
        )

    def forward(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        outputs32 = self.forward32(reference)
        condition32 = self.decode32(outputs32)
        outputs64 = self._renderer64()(
            reference, condition32=condition32
        )
        return {
            **outputs64,
            **{
                f"consolidated32_{name}": value
                for name, value in outputs32.items()
            },
            "selected32": condition32,
        }

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.decode32(self.forward32(reference))
        if resolution != 64:
            raise ValueError(
                "v1.10.1 supports only 32px and 64px output"
            )
        return self.decode64(self(reference))
