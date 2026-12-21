"""v1.7 guarded image-specific palette projection."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .hybrid_frequency import HybridFrequencyRenderer64


class PaletteProjectionHead(nn.Module):
    """Extract a compact palette and assign native-resolution pixels to it."""

    def __init__(
        self,
        hidden_channels: int,
        palette_size: int = 32,
        projection_channels: int = 16,
        assignment_channels: int = 64,
        patch_size: int = 4,
        colour_temperature: float = 0.18,
        attention_sigma: float = 0.22,
        kmeans_iterations: int = 4,
        edge_preserve_threshold: float | None = None,
    ) -> None:
        super().__init__()
        if palette_size < 2:
            raise ValueError("palette_size must be at least 2")
        if 64 % patch_size:
            raise ValueError("patch_size must divide 64")
        self.palette_size = int(palette_size)
        self.patch_size = int(patch_size)
        self.colour_temperature = float(colour_temperature)
        self.attention_sigma = float(attention_sigma)
        self.kmeans_iterations = int(kmeans_iterations)
        self.edge_preserve_threshold = (
            None
            if edge_preserve_threshold is None
            else float(edge_preserve_threshold)
        )
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        self.palette_attention = nn.Conv2d(
            hidden_channels, palette_size, 1
        )
        self.assignment = nn.Sequential(
            nn.Conv2d(
                projection_channels + 7,
                assignment_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, assignment_channels),
            nn.SiLU(),
            nn.Conv2d(
                assignment_channels,
                assignment_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, assignment_channels),
            nn.SiLU(),
        )
        self.assignment_output = nn.Conv2d(
            assignment_channels, palette_size, 1
        )
        self.route_output = nn.Conv2d(assignment_channels, 2, 1)
        self.difficulty_output = nn.Conv2d(
            assignment_channels, 1, 1
        )
        nn.init.zeros_(self.palette_attention.weight)
        nn.init.zeros_(self.palette_attention.bias)
        nn.init.zeros_(self.assignment_output.weight)
        nn.init.zeros_(self.assignment_output.bias)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            self.route_output.bias.copy_(torch.tensor([2.0, -2.0]))
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)

    def _attention_prior(
        self, height: int, width: int, device: torch.device
    ) -> torch.Tensor:
        rows = max(1, round(math.sqrt(self.palette_size / 2)))
        columns = math.ceil(self.palette_size / rows)
        centre_y = (
            torch.arange(rows, device=device, dtype=torch.float32) + 0.5
        ) / rows
        centre_x = (
            torch.arange(columns, device=device, dtype=torch.float32) + 0.5
        ) / columns
        centres = torch.cartesian_prod(centre_y, centre_x)[
            : self.palette_size
        ]
        y = (
            torch.arange(height, device=device, dtype=torch.float32) + 0.5
        ) / height
        x = (
            torch.arange(width, device=device, dtype=torch.float32) + 0.5
        ) / width
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        distance = (
            (grid_y[None] - centres[:, 0, None, None]).square()
            + (grid_x[None] - centres[:, 1, None, None]).square()
        )
        return -distance / (2.0 * self.attention_sigma**2)

    @staticmethod
    def _edge(rgb: torch.Tensor) -> torch.Tensor:
        normalized = rgb.float() / 255.0
        horizontal = F.pad(
            (normalized[:, :, :, 1:] - normalized[:, :, :, :-1])
            .abs()
            .mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (normalized[:, :, 1:, :] - normalized[:, :, :-1, :])
            .abs()
            .mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    @torch.no_grad()
    def _refine_palette(
        self,
        pixels: torch.Tensor,
        palette: torch.Tensor,
        visible: torch.Tensor,
    ) -> torch.Tensor:
        valid = visible.flatten(1)
        for _ in range(self.kmeans_iterations):
            distance = torch.cdist(
                pixels.transpose(1, 2), palette, p=2
            )
            distance = distance.masked_fill(
                ~valid[:, :, None], float("inf")
            )
            assignment = distance.argmin(dim=2)
            one_hot = F.one_hot(
                assignment, num_classes=self.palette_size
            ).to(pixels.dtype)
            one_hot = one_hot * valid[:, :, None]
            count = one_hot.sum(dim=1)
            updated = torch.einsum(
                "bnk,bnc->bkc",
                one_hot,
                pixels.transpose(1, 2),
            ) / count[:, :, None].clamp_min(1.0)
            palette = torch.where(
                (count > 0)[:, :, None], updated, palette
            )
        return palette

    def forward(
        self,
        hidden: torch.Tensor,
        base_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = base_rgb.shape
        attention_logits = self.palette_attention(hidden)
        attention_logits = attention_logits + self._attention_prior(
            height, width, base_rgb.device
        )[None]
        visible = alpha_coverage[:, None] >= 0.5
        attention_logits = attention_logits.masked_fill(
            ~visible, -1.0e4
        )
        attention = attention_logits.flatten(2).softmax(dim=-1)
        normalized_base = base_rgb.float() / 127.5 - 1.0
        palette = torch.einsum(
            "bkn,bcn->bkc",
            attention,
            normalized_base.flatten(2),
        )
        palette = self._refine_palette(
            normalized_base.flatten(2),
            palette,
            visible[:, 0],
        )
        colour_distance = (
            normalized_base[:, None] - palette[:, :, :, None, None]
        ).square().mean(dim=2)
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                normalized_base,
                self._edge(base_rgb)[:, None],
                alpha_coverage[:, None],
                torch.zeros(
                    batch,
                    2,
                    height,
                    width,
                    device=base_rgb.device,
                    dtype=normalized_base.dtype,
                ),
            ),
            dim=1,
        )
        assignment_features = self.assignment(features)
        assignment_logits = (
            -colour_distance / max(self.colour_temperature**2, 1.0e-6)
            + self.assignment_output(assignment_features)
        )
        assignment_probability = assignment_logits.softmax(dim=1)
        hard_index = assignment_probability.argmax(dim=1)
        hard = F.one_hot(
            hard_index, num_classes=self.palette_size
        ).permute(0, 3, 1, 2).to(assignment_probability.dtype)
        straight_through = (
            hard
            + assignment_probability
            - assignment_probability.detach()
        )
        hard_palette_rgb = (
            torch.einsum(
                "bkhw,bkc->bchw", straight_through, palette
            )
            + 1.0
        ) * 127.5
        palette_rgb = hard_palette_rgb
        if self.edge_preserve_threshold is not None:
            preserve = (
                self._edge(base_rgb)
                >= self.edge_preserve_threshold
            )
            palette_rgb = torch.where(
                preserve[:, None], base_rgb, palette_rgb
            )
        patch_features = F.avg_pool2d(
            assignment_features, self.patch_size, self.patch_size
        )
        return {
            "palette_colours": (palette + 1.0) * 127.5,
            "palette_assignment_logits": assignment_logits,
            "palette_assignment_probability": assignment_probability,
            "palette_index": hard_index,
            "hard_palette_rgb": hard_palette_rgb.clamp(
                0.0, 255.0
            ),
            "palette_rgb": palette_rgb.clamp(0.0, 255.0),
            "palette_route_logits_patch": self.route_output(
                patch_features
            ),
            "predicted_palette_difficulty_patch": F.softplus(
                self.difficulty_output(patch_features)
            )[:, 0],
        }


class PaletteProjectionRenderer64(nn.Module):
    """Frozen v1.6 renderer plus a guarded hard-palette projection."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        palette_size: int = 32,
        projection_channels: int = 16,
        assignment_channels: int = 64,
        patch_size: int = 4,
        colour_temperature: float = 0.18,
        attention_sigma: float = 0.22,
        kmeans_iterations: int = 4,
        edge_preserve_threshold: float | None = None,
        route_threshold: float = 0.5,
        noncircular_route_threshold: float | None = None,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = HybridFrequencyRenderer64.from_config(
            base_renderer_config
        )
        base = base_renderer_config["base_renderer"]
        compact = base["base_renderer"]
        hidden_channels = int(
            compact["hierarchy"].get("hidden_channels64", 192)
        )
        self.palette_head = PaletteProjectionHead(
            hidden_channels,
            palette_size=palette_size,
            projection_channels=projection_channels,
            assignment_channels=assignment_channels,
            patch_size=patch_size,
            colour_temperature=colour_temperature,
            attention_sigma=attention_sigma,
            kmeans_iterations=kmeans_iterations,
            edge_preserve_threshold=edge_preserve_threshold,
        )
        self.route_threshold = float(route_threshold)
        self.noncircular_route_threshold = (
            None
            if noncircular_route_threshold is None
            else float(noncircular_route_threshold)
        )
        self.freeze_base_renderer = bool(freeze_base_renderer)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> PaletteProjectionRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v17 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            palette_size=int(config.get("palette_size", 32)),
            projection_channels=int(
                config.get("projection_channels", 16)
            ),
            assignment_channels=int(
                config.get("assignment_channels", 64)
            ),
            patch_size=int(config.get("patch_size", 4)),
            colour_temperature=float(
                config.get("colour_temperature", 0.18)
            ),
            attention_sigma=float(
                config.get("attention_sigma", 0.22)
            ),
            kmeans_iterations=int(
                config.get("kmeans_iterations", 4)
            ),
            edge_preserve_threshold=(
                None
                if config.get("edge_preserve_threshold") is None
                else float(config["edge_preserve_threshold"])
            ),
            route_threshold=float(
                config.get("route_threshold", 0.5)
            ),
            noncircular_route_threshold=(
                None
                if config.get("noncircular_route_threshold") is None
                else float(config["noncircular_route_threshold"])
            ),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> PaletteProjectionRenderer64:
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

    def forward(
        self,
        reference: torch.Tensor,
        *,
        route_threshold: float | torch.Tensor | None = None,
        condition32: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            base = self.base_renderer(
                reference, condition32=condition32
            )
        palette = self.palette_head(
            base["hidden64"],
            base["selected_rgb"],
            base["alpha_coverage"],
        )
        probability = (
            palette["palette_route_logits_patch"]
            .float()
            .softmax(dim=1)[:, 1]
        )
        threshold: float | torch.Tensor
        if route_threshold is None:
            threshold = self.route_threshold
            if self.noncircular_route_threshold is not None:
                route = base["noncircular_route"]
                threshold = torch.where(
                    route,
                    torch.full_like(
                        route,
                        self.noncircular_route_threshold,
                        dtype=probability.dtype,
                    ),
                    torch.full_like(
                        route,
                        self.route_threshold,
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
        selected_patch = probability >= threshold
        selected_mask = F.interpolate(
            selected_patch[:, None].float(),
            size=(64, 64),
            mode="nearest",
        )[:, 0].bool()
        selected_rgb = torch.where(
            selected_mask[:, None],
            palette["palette_rgb"],
            base["selected_rgb"],
        )
        return {
            **base,
            **palette,
            "v1.6_safe_rgb": base["selected_rgb"],
            "palette_edit_probability_patch": probability,
            "palette_edit_patch": selected_patch,
            "palette_edit_mask": selected_mask,
            "selected_rgb": selected_rgb,
        }

    @staticmethod
    def _decode_rgb(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["selected_rgb"], outputs["alpha_coverage"]
        )

    def decode_base(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["v1.6_safe_rgb"], outputs["alpha_coverage"]
        )

    def decode_palette(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["palette_rgb"], outputs["alpha_coverage"]
        )

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.base_renderer.predict(
                reference, resolution=32
            )
        if resolution != 64:
            raise ValueError("v1.7 supports only 32px and 64px output")
        return self.decode64(self(reference))
