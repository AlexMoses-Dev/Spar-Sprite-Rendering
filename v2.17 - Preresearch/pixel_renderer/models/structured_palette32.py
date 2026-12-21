"""v2.10 structured categorical palette rendering at 32px."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .degradation_router128 import DegradationAwareRenderer128
from .detail_encoder import ResidualBlock


class StructuredPaletteHead32(nn.Module):
    """Predict an image palette and a categorical palette index per pixel."""

    def __init__(
        self,
        reference_channels: int = 96,
        projection_channels: int = 32,
        feature_channels: int = 96,
        decoder_blocks: int = 3,
        palette_slots: int = 96,
        palette_query_channels: int = 32,
        palette_offset_limit: float = 24.0,
        assignment_temperature: float = 0.7,
        assignment_distance_scale: float = 12.0,
    ) -> None:
        super().__init__()
        self.palette_slots = int(palette_slots)
        self.palette_offset_limit = float(palette_offset_limit)
        self.assignment_temperature = float(assignment_temperature)
        self.assignment_distance_scale = float(assignment_distance_scale)
        self.reference_projection = nn.Sequential(
            nn.Conv2d(reference_channels, projection_channels, 1),
            nn.GroupNorm(1, projection_channels),
            nn.SiLU(),
        )
        self.input_projection = nn.Sequential(
            nn.Conv2d(projection_channels + 10, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[ResidualBlock(feature_channels, feature_channels) for _ in range(decoder_blocks)]
        )
        self.palette_queries = nn.Parameter(
            torch.randn(self.palette_slots, palette_query_channels)
            / math.sqrt(palette_query_channels)
        )
        self.palette_offset = nn.Sequential(
            nn.Linear(palette_query_channels + 6, palette_query_channels),
            nn.SiLU(),
            nn.Linear(palette_query_channels, 3),
            nn.Tanh(),
        )
        self.assignment_output = nn.Conv2d(feature_channels, self.palette_slots, 1)
        self.alpha_output = nn.Conv2d(feature_channels, 1, 1)
        nn.init.zeros_(self.palette_offset[-2].weight)
        nn.init.zeros_(self.palette_offset[-2].bias)
        nn.init.zeros_(self.assignment_output.weight)
        nn.init.zeros_(self.assignment_output.bias)

    def _seed_palette(self, base32: torch.Tensor) -> torch.Tensor:
        """Use frequent base colours so the untrained hard route starts near the base."""
        palettes = []
        for image in base32:
            pixels = image[:3, image[3].bool()].transpose(0, 1)
            if pixels.numel() == 0:
                palettes.append(torch.zeros(self.palette_slots, 3, device=image.device))
                continue
            colours, counts = torch.unique(pixels, dim=0, return_counts=True)
            order = counts.argsort(descending=True)
            colours = colours[order[: self.palette_slots]].float()
            if len(colours) < self.palette_slots:
                repeat = torch.arange(
                    self.palette_slots - len(colours), device=image.device
                ) % len(colours)
                colours = torch.cat((colours, colours[repeat]), dim=0)
            palettes.append(colours)
        return torch.stack(palettes)

    def forward(
        self,
        reference_features: torch.Tensor,
        base32: torch.Tensor,
        nearest32: torch.Tensor,
        area32: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        reference = F.interpolate(
            self.reference_projection(reference_features),
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )
        features = torch.cat(
            (
                reference,
                base32[:, :3].float() / 127.5 - 1.0,
                nearest32[:, :3].float() / 127.5 - 1.0,
                area32[:, :3].float() / 127.5 - 1.0,
                base32[:, 3:4].float(),
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        palette_seed = self._seed_palette(base32)
        base_values = base32[:, :3].float()
        seed_distance = (
            base_values[:, None] - palette_seed[:, :, :, None, None]
        ).abs().mean(dim=2)
        attention_logits = -seed_distance.flatten(2) / self.assignment_distance_scale
        visible = base32[:, 3].flatten(1).bool()
        attention_logits = attention_logits.masked_fill(~visible[:, None], -1.0e4)
        attention = attention_logits.softmax(dim=-1)
        area_values = area32[:, :3].float().flatten(2).transpose(1, 2)
        attended_area = torch.einsum("bkn,bnc->bkc", attention, area_values)
        query = self.palette_queries[None].expand(hidden.shape[0], -1, -1)
        offset = self.palette_offset(
            torch.cat((query, palette_seed / 255.0, attended_area / 255.0), dim=-1)
        )
        palette = (palette_seed + offset * self.palette_offset_limit).clamp(0, 255)
        palette_distance = (
            base_values[:, None] - palette[:, :, :, None, None]
        ).abs().mean(dim=2)
        logits = (
            self.assignment_output(hidden)
            - palette_distance / self.assignment_distance_scale
        )
        probability = (logits / self.assignment_temperature).softmax(dim=1)
        choice = logits.argmax(dim=1)
        hard_probability = F.one_hot(choice, self.palette_slots).permute(0, 3, 1, 2)
        straight_through = hard_probability.float() - probability.detach() + probability
        soft_rgb = torch.einsum("bkhw,bkc->bchw", straight_through, palette)
        relaxed_rgb = torch.einsum("bkhw,bkc->bchw", probability, palette)
        hard_rgb = palette.gather(
            1, choice.flatten(1)[:, :, None].expand(-1, -1, 3)
        ).transpose(1, 2).reshape(-1, 3, 32, 32)
        alpha = base32[:, 3:4].long()
        candidate = torch.cat((hard_rgb.round().long() * alpha, alpha), dim=1)
        return {
            "structured_hidden32_v210": hidden,
            "structured_palette32_v210": palette,
            "structured_palette_attention32_v210": attention,
            "structured_assignment_logits32_v210": logits,
            "structured_assignment_probability32_v210": probability,
            "structured_choice32_v210": choice,
            "structured_soft_rgb32_v210": soft_rgb,
            "structured_relaxed_rgb32_v210": relaxed_rgb,
            "structured_alpha_logits32_v210": self.alpha_output(hidden)[:, 0],
            "structured_candidate32_v210": candidate,
        }


class LocalAdmissionHead32(nn.Module):
    """Predict signed utility, acceptance, and uncertainty for 2x2 edits."""

    def __init__(self, hidden_channels: int = 96, feature_channels: int = 64) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Conv2d(hidden_channels + 12, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
            ResidualBlock(feature_channels, feature_channels),
        )
        self.output = nn.Conv2d(feature_channels, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[1] = -2.0

    @staticmethod
    def _edge(rgb: torch.Tensor) -> torch.Tensor:
        value = rgb[:, :3].float() / 255.0
        horizontal = F.pad(
            (value[:, :, :, 1:] - value[:, :, :, :-1]).abs().mean(dim=1),
            (1, 0, 0, 0),
        )
        vertical = F.pad(
            (value[:, :, 1:, :] - value[:, :, :-1, :]).abs().mean(dim=1),
            (0, 0, 1, 0),
        )
        return torch.maximum(horizontal, vertical)

    def forward(
        self, hidden: torch.Tensor, base32: torch.Tensor, candidate32: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        base = base32[:, :3].float()
        candidate = candidate32[:, :3].float()
        features = torch.cat(
            (
                hidden,
                base / 127.5 - 1.0,
                candidate / 127.5 - 1.0,
                (candidate - base) / 32.0,
                self._edge(base32)[:, None],
                self._edge(candidate32)[:, None],
                base32[:, 3:4].float(),
            ),
            dim=1,
        )
        values = F.avg_pool2d(self.output(self.input_projection(features)), 2, 2)
        return {
            "predicted_patch_utility32_v210": values[:, 0],
            "patch_acceptance_logit32_v210": values[:, 1],
            "predicted_patch_log_variance32_v210": values[:, 2].clamp(-4.0, 4.0),
        }


class StructuredPaletteRenderer128(nn.Module):
    """Frozen v2.8 with guarded structured categorical rendering at 32px."""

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
        admission_channels: int = 64,
        admission_threshold32: float = 1.0e9,
        uncertainty_penalty: float = 1.0,
        classification_score_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.base_renderer = DegradationAwareRenderer128.from_config(base_renderer_config)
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
        self.admission_head32 = LocalAdmissionHead32(feature_channels, admission_channels)
        self.admission_threshold32 = float(admission_threshold32)
        self.uncertainty_penalty = float(uncertainty_penalty)
        self.classification_score_weight = float(classification_score_weight)
        self.freeze_base()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> StructuredPaletteRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v210 requires base_renderer")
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
            admission_channels=int(config.get("admission_channels", 64)),
            admission_threshold32=float(config.get("admission_threshold32", 1.0e9)),
            uncertainty_penalty=float(config.get("uncertainty_penalty", 1.0)),
            classification_score_weight=float(
                config.get("classification_score_weight", 0.25)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> StructuredPaletteRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.base_renderer.eval()
        return self

    def load_base_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        self.freeze_base()

    def _structured(
        self, reference: torch.Tensor, base: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        base32 = base["selected32"]
        nearest = self.base_renderer.base_renderer._decode_reference(reference, 32, "nearest")
        area = self.base_renderer.base_renderer._decode_reference(reference, 32, "area")
        nearest = self.base_renderer._with_base_alpha(nearest, base32)
        area = self.base_renderer._with_base_alpha(area, base32)
        structured = self.structured_head32(
            base["reference128"], base32, nearest, area
        )
        admission = self.admission_head32(
            structured["structured_hidden32_v210"],
            base32,
            structured["structured_candidate32_v210"],
        )
        uncertainty = admission["predicted_patch_log_variance32_v210"].mul(0.5).exp()
        score = (
            admission["predicted_patch_utility32_v210"]
            - self.uncertainty_penalty * uncertainty
            + self.classification_score_weight
            * admission["patch_acceptance_logit32_v210"]
        )
        accepted_patch = score >= self.admission_threshold32
        accepted = F.interpolate(
            accepted_patch[:, None].float(), size=(32, 32), mode="nearest"
        ).bool()
        selected = torch.where(
            accepted,
            structured["structured_candidate32_v210"],
            base32,
        )
        return {
            **structured,
            **admission,
            "base32_v210": base32,
            "admission_score_patch32_v210": score,
            "accepted_patch32_v210": accepted_patch,
            "accepted32_v210": accepted_patch.flatten(1).any(dim=1),
            "selected32": selected,
        }

    def forward(
        self, reference: torch.Tensor, *, cascade_resolution: int = 128
    ) -> dict[str, torch.Tensor]:
        if cascade_resolution not in (32, 64, 128):
            raise ValueError("cascade_resolution must be 32, 64, or 128")
        with torch.no_grad():
            base = self.base_renderer(reference, cascade_resolution=cascade_resolution)
        structured = self._structured(reference, base)
        outputs32 = {**base, **structured}
        if cascade_resolution == 32:
            return outputs32
        with torch.no_grad():
            selected64, cascade64 = self.base_renderer._recompute64(
                reference, base, structured["selected32"]
            )
        outputs64 = {
            **outputs32,
            **cascade64,
            "base64_v210": base["selected64"],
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
            "base128_v210": base["selected128_pixels_v28"],
            "selected128_pixels_v210": selected128,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return outputs["selected128_pixels_v210"]

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor, resolution: int = 128) -> torch.Tensor:
        outputs = self(reference, cascade_resolution=resolution)
        if resolution == 32:
            return outputs["selected32"]
        if resolution == 64:
            return outputs["selected64"]
        if resolution != 128:
            raise ValueError("v2.10 supports 32px, 64px, and 128px output")
        return self.decode128(outputs)
