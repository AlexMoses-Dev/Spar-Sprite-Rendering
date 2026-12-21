"""v2.10 structured categorical palette rendering at 32px."""

# The head predicts colour assignments from a structured palette.

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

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
        # Limit how far each proposed colour can drift from its starting point.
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
        # Learn a separate spatial query for each palette slot.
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
            # Count only colours inside the sprite's silhouette.
            pixels = image[:3, image[3].bool()].transpose(0, 1)
            if pixels.numel() == 0:
                palettes.append(torch.zeros(self.palette_slots, 3, device=image.device))
                continue
            colours, counts = torch.unique(pixels, dim=0, return_counts=True)
            # Give the most frequent colours the first slots.
            order = counts.argsort(descending=True)
            colours = colours[order[: self.palette_slots]].float()
            if len(colours) < self.palette_slots:
                # Repeat available colours when the sprite uses fewer colours than slots.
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
        # Resize the source once to match the candidate grid.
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
        # Start from colours that already occur in the base sprite.
        palette_seed = self._seed_palette(base32)
        base_values = base32[:, :3].float()
        # Start each palette slot near colours that match its seed.
        seed_distance = (
            base_values[:, None] - palette_seed[:, :, :, None, None]
        ).abs().mean(dim=2)
        attention_logits = -seed_distance.flatten(2) / self.assignment_distance_scale
        visible = base32[:, 3].flatten(1).bool()
        # Transparent pixels should have no say in the palette.
        attention_logits = attention_logits.masked_fill(~visible[:, None], -1.0e4)
        attention = attention_logits.softmax(dim=-1)
        area_values = area32[:, :3].float().flatten(2).transpose(1, 2)
        # Pool area samples using the weights learned for each palette entry.
        attended_area = torch.einsum("bkn,bnc->bkc", attention, area_values)
        query = self.palette_queries[None].expand(hidden.shape[0], -1, -1)
        # Bound the learned adjustment before updating each entry.
        offset = self.palette_offset(
            torch.cat((query, palette_seed / 255.0, attended_area / 255.0), dim=-1)
        )
        palette = (palette_seed + offset * self.palette_offset_limit).clamp(0, 255)
        palette_distance = (
            base_values[:, None] - palette[:, :, :, None, None]
        ).abs().mean(dim=2)
        # Combine the network's choice with the cost of changing colour.
        logits = (
            self.assignment_output(hidden)
            - palette_distance / self.assignment_distance_scale
        )
        probability = (logits / self.assignment_temperature).softmax(dim=1)
        choice = logits.argmax(dim=1)
        hard_probability = F.one_hot(choice, self.palette_slots).permute(0, 3, 1, 2)
        # Use hard assignments in the render and soft probabilities for gradients.
        straight_through = hard_probability.float() - probability.detach() + probability
        # Keep the weighted blend alongside the discrete rendering.
        soft_rgb = torch.einsum("bkhw,bkc->bchw", straight_through, palette)
        relaxed_rgb = torch.einsum("bkhw,bkc->bchw", probability, palette)
        hard_rgb = palette.gather(
            1, choice.flatten(1)[:, :, None].expand(-1, -1, 3)
        ).transpose(1, 2).reshape(-1, 3, 32, 32)
        # Inherit the base silhouette when assembling the candidate.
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
