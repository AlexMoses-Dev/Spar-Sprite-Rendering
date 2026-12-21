"""v1.8 native joint-palette 32px decoder with guarded 64px conditioning."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .dual_palette import DualPaletteRenderer64


class NativePaletteDecoder32(nn.Module):
    """Predict palette slots and joint per-pixel colour assignments."""

    def __init__(
        self,
        hidden_channels: int,
        palette_size: int = 64,
        feature_channels: int = 96,
        patch_size: int = 2,
        colour_temperature: float = 0.16,
        attention_sigma: float = 0.24,
        kmeans_iterations: int = 4,
        max_palette_offset: float = 24.0,
    ) -> None:
        super().__init__()
        if 32 % patch_size:
            raise ValueError("patch_size must divide 32")
        self.palette_size = int(palette_size)
        self.patch_size = int(patch_size)
        self.colour_temperature = float(colour_temperature)
        self.attention_sigma = float(attention_sigma)
        self.kmeans_iterations = int(kmeans_iterations)
        self.max_palette_offset = float(max_palette_offset)
        self.features = nn.Sequential(
            nn.Conv2d(hidden_channels + 5, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.palette_attention = nn.Conv2d(
            feature_channels, palette_size, 1
        )
        self.palette_offset = nn.Linear(
            feature_channels, palette_size * 3
        )
        self.slot_activation = nn.Linear(
            feature_channels, palette_size
        )
        self.assignment_output = nn.Conv2d(
            feature_channels, palette_size, 1
        )
        router_input = feature_channels + 3 * 4 + 1
        self.router = nn.Sequential(
            nn.Conv2d(router_input, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
            nn.Conv2d(feature_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.route_output = nn.Conv2d(feature_channels, 4, 1)
        self.difficulty_output = nn.Conv2d(feature_channels, 1, 1)
        nn.init.zeros_(self.palette_attention.weight)
        nn.init.zeros_(self.palette_attention.bias)
        nn.init.zeros_(self.palette_offset.weight)
        nn.init.zeros_(self.palette_offset.bias)
        nn.init.zeros_(self.slot_activation.weight)
        nn.init.constant_(self.slot_activation.bias, 2.0)
        nn.init.zeros_(self.assignment_output.weight)
        nn.init.zeros_(self.assignment_output.bias)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            self.route_output.bias.copy_(
                torch.tensor([2.0, -1.0, -1.0, -1.0])
            )
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)

    def _attention_prior(
        self, device: torch.device
    ) -> torch.Tensor:
        rows = max(1, round(math.sqrt(self.palette_size)))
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
        axis = (
            torch.arange(32, device=device, dtype=torch.float32) + 0.5
        ) / 32
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        distance = (
            (grid_y[None] - centres[:, 0, None, None]).square()
            + (grid_x[None] - centres[:, 1, None, None]).square()
        )
        return -distance / (2.0 * self.attention_sigma**2)

    @staticmethod
    def _edge(rgb: torch.Tensor) -> torch.Tensor:
        normalized = rgb.float() / 255.0
        horizontal = F.pad(
            (
                normalized[:, :, :, 1:]
                - normalized[:, :, :, :-1]
            )
            .abs()
            .mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (
                normalized[:, :, 1:, :]
                - normalized[:, :, :-1, :]
            )
            .abs()
            .mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    @torch.no_grad()
    def _refine_palette(
        self,
        guide: torch.Tensor,
        palette: torch.Tensor,
        visible: torch.Tensor,
    ) -> torch.Tensor:
        pixels = guide.flatten(2).transpose(1, 2)
        valid = visible.flatten(1)
        for _ in range(self.kmeans_iterations):
            distance = torch.cdist(pixels, palette, p=2)
            distance = distance.masked_fill(
                ~valid[:, :, None], float("inf")
            )
            assignment = distance.argmin(dim=2)
            one_hot = F.one_hot(
                assignment, num_classes=self.palette_size
            ).to(guide.dtype)
            one_hot = one_hot * valid[:, :, None]
            count = one_hot.sum(dim=1)
            updated = torch.einsum(
                "bnk,bnc->bkc", one_hot, pixels
            ) / count[:, :, None].clamp_min(1.0)
            palette = torch.where(
                (count > 0)[:, :, None], updated, palette
            )
        return palette

    def forward(
        self,
        hidden: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        candidates: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized_guide = guide_rgb.float() / 127.5 - 1.0
        edge = self._edge(guide_rgb)
        features = self.features(
            torch.cat(
                (
                    hidden,
                    normalized_guide,
                    alpha_coverage[:, None],
                    edge[:, None],
                ),
                dim=1,
            )
        )
        visible = alpha_coverage >= 0.5
        attention_logits = (
            self.palette_attention(features)
            + self._attention_prior(features.device)[None]
        ).masked_fill(~visible[:, None], -1.0e4)
        attention = attention_logits.flatten(2).softmax(dim=-1)
        palette = torch.einsum(
            "bkn,bcn->bkc",
            attention,
            normalized_guide.flatten(2),
        )
        palette = self._refine_palette(
            normalized_guide, palette, visible
        )
        pooled = features.mean(dim=(2, 3))
        offset = (
            self.palette_offset(pooled)
            .reshape(-1, self.palette_size, 3)
            .tanh()
            * (self.max_palette_offset / 127.5)
        )
        palette = (palette + offset).clamp(-1.0, 1.0)
        activation = self.slot_activation(pooled).sigmoid()
        colour_distance = (
            normalized_guide[:, None]
            - palette[:, :, :, None, None]
        ).square().mean(dim=2)
        assignment_logits = (
            -colour_distance / max(self.colour_temperature**2, 1.0e-6)
            + self.assignment_output(features)
            + activation.clamp_min(1.0e-4).log()[:, :, None, None]
        )
        probability = assignment_logits.softmax(dim=1)
        index = probability.argmax(dim=1)
        hard = F.one_hot(
            index, num_classes=self.palette_size
        ).permute(0, 3, 1, 2).to(probability.dtype)
        straight_through = hard + probability - probability.detach()
        native_rgb = (
            torch.einsum(
                "bkhw,bkc->bchw", straight_through, palette
            )
            + 1.0
        ) * 127.5
        router_candidates = candidates.clone()
        router_candidates[:, 3] = native_rgb
        normalized_candidates = (
            router_candidates.float() / 127.5 - 1.0
        )
        router_features = self.router(
            torch.cat(
                (
                    features,
                    normalized_candidates.flatten(1, 2),
                    alpha_coverage[:, None],
                ),
                dim=1,
            )
        )
        patch_features = F.avg_pool2d(
            router_features, self.patch_size, self.patch_size
        )
        return {
            "native_palette_colours": (palette + 1.0) * 127.5,
            "native_slot_activation": activation,
            "native_assignment_logits": assignment_logits,
            "native_assignment_probability": probability,
            "native_palette_index": index,
            "native_palette_rgb": native_rgb.clamp(0.0, 255.0),
            "native_route_logits_patch": self.route_output(
                patch_features
            ),
            "native_difficulty_patch": F.softplus(
                self.difficulty_output(patch_features)
            )[:, 0],
        }


class NativePaletteRenderer64(nn.Module):
    """v1.8 native palette candidate over the frozen v1.7.1 stack."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        palette_size: int = 64,
        feature_channels: int = 96,
        patch_size: int = 2,
        colour_temperature: float = 0.16,
        attention_sigma: float = 0.24,
        kmeans_iterations: int = 4,
        max_palette_offset: float = 24.0,
        route_confidence_threshold: float = 0.5,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = DualPaletteRenderer64.from_config(
            base_renderer_config
        )
        renderer32 = self._renderer32()
        hidden_channels = int(renderer32.position.shape[1])
        self.native_decoder = NativePaletteDecoder32(
            hidden_channels,
            palette_size=palette_size,
            feature_channels=feature_channels,
            patch_size=patch_size,
            colour_temperature=colour_temperature,
            attention_sigma=attention_sigma,
            kmeans_iterations=kmeans_iterations,
            max_palette_offset=max_palette_offset,
        )
        if renderer32.position.shape[1] != hidden_channels:
            raise ValueError("embedded renderer32 hidden size mismatch")
        self.route_confidence_threshold = float(
            route_confidence_threshold
        )
        self.freeze_base_renderer = bool(freeze_base_renderer)
        if self.freeze_base_renderer:
            self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> NativePaletteRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v18 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            palette_size=int(config.get("palette_size", 64)),
            feature_channels=int(
                config.get("feature_channels", 96)
            ),
            patch_size=int(config.get("patch_size", 2)),
            colour_temperature=float(
                config.get("colour_temperature", 0.16)
            ),
            attention_sigma=float(
                config.get("attention_sigma", 0.24)
            ),
            kmeans_iterations=int(
                config.get("kmeans_iterations", 4)
            ),
            max_palette_offset=float(
                config.get("max_palette_offset", 24.0)
            ),
            route_confidence_threshold=float(
                config.get("route_confidence_threshold", 0.5)
            ),
            freeze_base_renderer=bool(
                config.get("freeze_base_renderer", True)
            ),
        )

    def _renderer32(self) -> nn.Module:
        return (
            self.base_renderer.base_renderer.base_renderer.base_renderer
            .base_renderer.renderer64.renderer32
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> NativePaletteRenderer64:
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

    @staticmethod
    def _reference_candidate(
        reference: torch.Tensor, mode: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (
            F.interpolate(
                reference[:, :3],
                size=(32, 32),
                mode=mode,
            )
            + 1.0
        ) * 127.5
        alpha = (
            torch.ones(
                reference.shape[0],
                32,
                32,
                device=reference.device,
                dtype=reference.dtype,
            )
            if reference.shape[1] < 4
            else F.interpolate(
                reference[:, 3:4],
                size=(32, 32),
                mode=("area" if mode == "area" else "nearest-exact"),
            )[:, 0]
        )
        return rgb.clamp(0.0, 255.0), alpha

    def _native_features(
        self, reference: torch.Tensor
    ) -> torch.Tensor:
        renderer32 = self._renderer32()
        encoded = renderer32.encode_reference(reference)["f32"]
        return renderer32.decoder(encoded + renderer32.position)

    def forward32(
        self,
        reference: torch.Tensor,
        *,
        force_candidate: int | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer.forward32(reference)
            safe = self.base_renderer.decode32(base)
            area_rgb, area_alpha = self._reference_candidate(
                reference, "area"
            )
            nearest_rgb, nearest_alpha = self._reference_candidate(
                reference, "nearest-exact"
            )
            hidden = self._native_features(reference)
        safe_rgb = safe[:, :3].float()
        safe_alpha = safe[:, 3].float()
        alpha = safe_alpha
        # Start palette discovery from the strongest current pixel-art
        # interpretation. Area and nearest remain independent router
        # candidates, so the native branch does not need to relearn the
        # v1.7.1 colour/structure correction before it can improve it.
        guide_rgb = safe_rgb
        placeholder_native = safe_rgb
        candidates = torch.stack(
            (safe_rgb, area_rgb, nearest_rgb, placeholder_native),
            dim=1,
        )
        native = self.native_decoder(
            hidden, guide_rgb, alpha, candidates
        )
        candidates = candidates.clone()
        candidates[:, 3] = native["native_palette_rgb"]
        probability_patch = (
            native["native_route_logits_patch"].float().softmax(dim=1)
        )
        if force_candidate is None:
            confidence, selected_patch = probability_patch.max(dim=1)
            selected_patch = torch.where(
                confidence >= self.route_confidence_threshold,
                selected_patch,
                torch.zeros_like(selected_patch),
            )
        else:
            selected_patch = torch.full(
                probability_patch.shape[0:1]
                + probability_patch.shape[2:],
                int(force_candidate),
                device=probability_patch.device,
                dtype=torch.long,
            )
        selected_index = F.interpolate(
            selected_patch[:, None].float(),
            size=(32, 32),
            mode="nearest",
        )[:, 0].long()
        gather = selected_index[:, None, None].expand(
            -1, 1, 3, -1, -1
        )
        selected_rgb = candidates.gather(1, gather).squeeze(1)
        return {
            **native,
            "candidates32_rgb": candidates,
            "candidate32_alpha": torch.stack(
                (safe_alpha, area_alpha, nearest_alpha, alpha),
                dim=1,
            ),
            "native_route_probability_patch": probability_patch,
            "native_selected_candidate_patch": selected_patch,
            "native_selected_candidate": selected_index,
            "selected_rgb": selected_rgb,
            "alpha_coverage": alpha,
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

    def forward(
        self, reference: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        outputs32 = self.forward32(reference)
        condition32 = self.decode32(outputs32)
        context = (
            torch.no_grad()
            if self.freeze_base_renderer
            else torch.enable_grad()
        )
        with context:
            outputs64 = self.base_renderer.base_renderer(
                reference, condition32=condition32
            )
        return {
            **outputs64,
            **{
                f"native32_{name}": value
                for name, value in outputs32.items()
            },
            "selected32": condition32,
        }

    def decode64(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.base_renderer.base_renderer.decode64(outputs)

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.decode32(self.forward32(reference))
        if resolution != 64:
            raise ValueError("v1.8 supports only 32px and 64px output")
        return self.decode64(self(reference))
