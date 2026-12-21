"""v1.7.1 dual-resolution guarded palette renderer."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .palette_projection import (
    PaletteProjectionHead,
    PaletteProjectionRenderer64,
)


class DualPaletteRenderer64(nn.Module):
    """Native 32px palette projection conditioning the v1.7 64px stack."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        palette_size32: int = 24,
        feature_channels32: int = 32,
        assignment_channels32: int = 48,
        patch_size32: int = 2,
        colour_temperature32: float = 0.16,
        attention_sigma32: float = 0.25,
        kmeans_iterations32: int = 4,
        edge_preserve_threshold32: float | None = 0.10,
        route_threshold32: float = 0.5,
        noncircular_route_threshold32: float | None = None,
        noncircular_area32: bool = False,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = PaletteProjectionRenderer64.from_config(
            base_renderer_config
        )
        self.features32 = nn.Sequential(
            nn.Conv2d(5, feature_channels32, 3, padding=1),
            nn.GroupNorm(1, feature_channels32),
            nn.SiLU(),
            nn.Conv2d(
                feature_channels32,
                feature_channels32,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, feature_channels32),
            nn.SiLU(),
        )
        self.palette32 = PaletteProjectionHead(
            feature_channels32,
            palette_size=palette_size32,
            projection_channels=max(8, feature_channels32 // 2),
            assignment_channels=assignment_channels32,
            patch_size=patch_size32,
            colour_temperature=colour_temperature32,
            attention_sigma=attention_sigma32,
            kmeans_iterations=kmeans_iterations32,
            edge_preserve_threshold=edge_preserve_threshold32,
        )
        self.route_threshold32 = float(route_threshold32)
        self.noncircular_route_threshold32 = (
            None
            if noncircular_route_threshold32 is None
            else float(noncircular_route_threshold32)
        )
        self.freeze_base_renderer = bool(freeze_base_renderer)
        self.noncircular_area32 = bool(noncircular_area32)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> DualPaletteRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v171 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            palette_size32=int(config.get("palette_size32", 24)),
            feature_channels32=int(
                config.get("feature_channels32", 32)
            ),
            assignment_channels32=int(
                config.get("assignment_channels32", 48)
            ),
            patch_size32=int(config.get("patch_size32", 2)),
            colour_temperature32=float(
                config.get("colour_temperature32", 0.16)
            ),
            attention_sigma32=float(
                config.get("attention_sigma32", 0.25)
            ),
            kmeans_iterations32=int(
                config.get("kmeans_iterations32", 4)
            ),
            edge_preserve_threshold32=(
                None
                if config.get("edge_preserve_threshold32") is None
                else float(config["edge_preserve_threshold32"])
            ),
            route_threshold32=float(
                config.get("route_threshold32", 0.5)
            ),
            noncircular_route_threshold32=(
                None
                if config.get(
                    "noncircular_route_threshold32"
                )
                is None
                else float(
                    config["noncircular_route_threshold32"]
                )
            ),
            noncircular_area32=bool(
                config.get("noncircular_area32", False)
            ),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> DualPaletteRenderer64:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        if self.freeze_base_renderer:
            self.base_renderer.eval()
        return self

    def load_base_state(
        self, state: Mapping[str, torch.Tensor]
    ) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        if self.freeze_base_renderer:
            self.freeze_base()

    def _noncircular_route(
        self, reference: torch.Tensor
    ) -> torch.Tensor:
        compact = (
            self.base_renderer.base_renderer.base_renderer.base_renderer
        )
        return compact._noncircular_route(reference)

    @staticmethod
    def _nearest32(reference: torch.Tensor) -> torch.Tensor:
        return (
            (F.interpolate(
                reference[:, :3],
                size=(32, 32),
                mode="nearest-exact",
            ) + 1.0)
            * 127.5
        ).clamp(0.0, 255.0)

    @staticmethod
    def _area32(
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (
            F.interpolate(
                reference[:, :3],
                size=(32, 32),
                mode="area",
            )
            + 1.0
        ) * 127.5
        if reference.shape[1] < 4:
            alpha = torch.ones(
                reference.shape[0],
                32,
                32,
                device=reference.device,
                dtype=reference.dtype,
            )
        else:
            alpha = F.interpolate(
                reference[:, 3:4],
                size=(32, 32),
                mode="area",
            )[:, 0]
        return rgb.clamp(0.0, 255.0), alpha

    def forward32(
        self,
        reference: torch.Tensor,
        *,
        route_threshold: float | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            model32 = self.base_renderer.predict(
                reference, resolution=32
            )
            area_rgb, area_alpha = self._area32(reference)
            noncircular = self._noncircular_route(reference)
        model_rgb = model32[:, :3].float()
        model_alpha = model32[:, 3].float()
        use_area = noncircular & self.noncircular_area32
        base_rgb = torch.where(
            use_area[:, None, None, None],
            area_rgb,
            model_rgb,
        )
        alpha = torch.where(
            use_area[:, None, None],
            area_alpha,
            model_alpha,
        )
        normalized = base_rgb / 127.5 - 1.0
        edge = PaletteProjectionHead._edge(base_rgb)
        hidden = self.features32(
            torch.cat(
                (normalized, alpha[:, None], edge[:, None]),
                dim=1,
            )
        )
        palette = self.palette32(hidden, base_rgb, alpha)
        probability = (
            palette["palette_route_logits_patch"]
            .float()
            .softmax(dim=1)[:, 1]
        )
        threshold: float | torch.Tensor
        if route_threshold is None:
            threshold = self.route_threshold32
            if self.noncircular_route_threshold32 is not None:
                route = self._noncircular_route(reference)
                threshold = torch.where(
                    route,
                    torch.full_like(
                        route,
                        self.noncircular_route_threshold32,
                        dtype=probability.dtype,
                    ),
                    torch.full_like(
                        route,
                        self.route_threshold32,
                        dtype=probability.dtype,
                    ),
                )
        else:
            threshold = route_threshold
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(
                device=probability.device,
                dtype=probability.dtype,
            ).reshape(-1, 1, 1)
        edit_patch = probability >= threshold
        edit_mask = F.interpolate(
            edit_patch[:, None].float(),
            size=(32, 32),
            mode="nearest",
        )[:, 0].bool()
        selected_rgb = torch.where(
            edit_mask[:, None],
            palette["palette_rgb"],
            base_rgb,
        )
        return {
            **palette,
            "v1.6_safe_rgb": base_rgb,
            "model32_rgb": model_rgb,
            "area32_rgb": area_rgb,
            "noncircular_area32_route": use_area,
            "nearest_rgb": self._nearest32(reference),
            "alpha_coverage": alpha,
            "palette_edit_probability_patch": probability,
            "palette_edit_patch": edit_patch,
            "palette_edit_mask": edit_mask,
            "selected_rgb": selected_rgb,
        }

    @staticmethod
    def _decode_rgb(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def decode32(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    def decode_palette32(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["palette_rgb"], outputs["alpha_coverage"]
        )

    def forward(
        self,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs32 = self.forward32(reference)
        condition32 = self.decode32(outputs32)
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            outputs64 = self.base_renderer(
                reference, condition32=condition32
            )
        return {
            **outputs64,
            **{
                f"resolution32_{name}": value
                for name, value in outputs32.items()
            },
            "selected32": condition32,
        }

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.base_renderer.decode64(outputs)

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
                "v1.7.1 supports only 32px and 64px output"
            )
        return self.decode64(self(reference))
