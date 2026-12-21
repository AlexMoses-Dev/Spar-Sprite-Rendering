"""v2.4 semantic gain regression for 128px palette admission."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .cluster_refinement128 import ClusterRefinementRenderer128
from .detail_encoder import ResidualBlock
from .native_detail128 import NativeDetailHead128


class SemanticPaletteGainHead128(nn.Module):
    """Regress palette-edit benefit from render and frozen semantic features."""

    render_channels = 19

    def __init__(
        self,
        reference_channels: int = 96,
        hierarchy_channels: int = 96,
        native_channels: int = 128,
        semantic_projection_channels: int = 8,
        global_context_channels: int = 8,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 2,
        maximum_predicted_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if 128 % patch_size:
            raise ValueError("patch_size must divide 128")
        self.patch_size = int(patch_size)
        self.maximum_predicted_gain = float(maximum_predicted_gain)
        self.reference_projection = nn.Sequential(
            nn.Conv2d(
                reference_channels, semantic_projection_channels, 1
            ),
            nn.GroupNorm(1, semantic_projection_channels),
            nn.SiLU(),
        )
        self.hierarchy_projection = nn.Sequential(
            nn.Conv2d(
                hierarchy_channels, semantic_projection_channels, 1
            ),
            nn.GroupNorm(1, semantic_projection_channels),
            nn.SiLU(),
        )
        self.native_projection = nn.Sequential(
            nn.Conv2d(native_channels, semantic_projection_channels, 1),
            nn.GroupNorm(1, semantic_projection_channels),
            nn.SiLU(),
        )
        semantic_channels = semantic_projection_channels * 3
        self.global_projection = nn.Sequential(
            nn.Conv2d(semantic_channels, global_context_channels, 1),
            nn.SiLU(),
        )
        input_channels = (
            self.render_channels
            + semantic_channels
            + global_context_channels
        )
        self.input_projection = nn.Sequential(
            nn.Conv2d(input_channels, feature_channels, 3, padding=1),
            nn.GroupNorm(1, feature_channels),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            *[
                ResidualBlock(feature_channels, feature_channels)
                for _ in range(decoder_blocks)
            ]
        )
        self.gain_output = nn.Conv2d(feature_channels, 1, 1)
        nn.init.zeros_(self.gain_output.weight)
        nn.init.zeros_(self.gain_output.bias)

    def forward(
        self,
        reference128: torch.Tensor,
        hierarchy_hidden128: torch.Tensor,
        native_hidden128: torch.Tensor,
        base_rgb: torch.Tensor,
        candidate_rgb: torch.Tensor,
        selected64: torch.Tensor,
        alpha: torch.Tensor,
        palette_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        render = NativeDetailHead128._edge
        up64 = F.interpolate(
            selected64[:, :3].float(), size=(128, 128), mode="nearest"
        )
        delta = candidate_rgb.float() - base_rgb.float()
        base_edge = render(base_rgb)[:, None]
        candidate_edge = render(candidate_rgb)[:, None]
        base_value = base_rgb.float() / 255.0
        candidate_value = candidate_rgb.float() / 255.0
        base_variation = (
            base_value - F.avg_pool2d(base_value, 3, 1, 1)
        ).abs().mean(dim=1, keepdim=True)
        candidate_variation = (
            candidate_value - F.avg_pool2d(candidate_value, 3, 1, 1)
        ).abs().mean(dim=1, keepdim=True)
        semantics = torch.cat(
            (
                self.reference_projection(reference128),
                self.hierarchy_projection(hierarchy_hidden128),
                self.native_projection(native_hidden128),
            ),
            dim=1,
        )
        global_context = F.adaptive_avg_pool2d(
            self.global_projection(semantics), 1
        ).expand(-1, -1, 128, 128)
        features = torch.cat(
            (
                base_rgb.float() / 127.5 - 1.0,
                candidate_rgb.float() / 127.5 - 1.0,
                up64 / 127.5 - 1.0,
                delta / 4.0,
                delta.abs().mean(dim=1, keepdim=True) / 4.0,
                base_edge,
                candidate_edge,
                base_variation,
                candidate_variation,
                alpha[:, None].float(),
                palette_mask[:, None].float(),
                semantics,
                global_context,
            ),
            dim=1,
        )
        hidden = self.decoder(self.input_projection(features))
        gain = (
            self.gain_output(hidden).tanh()
            * self.maximum_predicted_gain
        )
        gain_patch = F.avg_pool2d(
            gain, self.patch_size, self.patch_size
        )[:, 0]
        return {
            "semantic_palette_hidden128_v24": hidden,
            "predicted_palette_gain_patch_v24": gain_patch,
        }


class SemanticPaletteGainRenderer128(nn.Module):
    """Frozen v2.2 plus semantic regression of palette-edit utility."""

    max_resolution = 128

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        semantic_projection_channels: int = 8,
        global_context_channels: int = 8,
        feature_channels: int = 48,
        decoder_blocks: int = 3,
        patch_size: int = 2,
        maximum_predicted_gain: float = 1.0,
        admission_threshold: float = 1.000001,
    ) -> None:
        super().__init__()
        self.base_renderer = ClusterRefinementRenderer128.from_config(
            base_renderer_config
        )
        self.gain_head = SemanticPaletteGainHead128(
            semantic_projection_channels=semantic_projection_channels,
            global_context_channels=global_context_channels,
            feature_channels=feature_channels,
            decoder_blocks=decoder_blocks,
            patch_size=patch_size,
            maximum_predicted_gain=maximum_predicted_gain,
        )
        self.patch_size = int(patch_size)
        self.admission_threshold = float(admission_threshold)
        self.freeze_base()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> SemanticPaletteGainRenderer128:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError("hierarchical128_v24 config requires base_renderer")
        return cls(
            base_renderer_config=base,
            semantic_projection_channels=int(
                config.get("semantic_projection_channels", 8)
            ),
            global_context_channels=int(
                config.get("global_context_channels", 8)
            ),
            feature_channels=int(config.get("feature_channels", 48)),
            decoder_blocks=int(config.get("decoder_blocks", 3)),
            patch_size=int(config.get("patch_size", 2)),
            maximum_predicted_gain=float(
                config.get("maximum_predicted_gain", 1.0)
            ),
            admission_threshold=float(
                config.get("admission_threshold", 1.000001)
            ),
        )

    def freeze_base(self) -> None:
        self.base_renderer.eval()
        for parameter in self.base_renderer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> SemanticPaletteGainRenderer128:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        self.base_renderer.eval()
        return self

    def load_base_state(self, state: Mapping[str, torch.Tensor]) -> None:
        self.base_renderer.load_state_dict(state, strict=True)
        self.freeze_base()

    def forward(
        self,
        reference: torch.Tensor,
        *,
        admission_threshold: float | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            base = self.base_renderer(reference)
        proposal = self.gain_head(
            base["reference128"],
            base["hidden128"],
            base["native_hidden128"],
            base["selected128_rgb"],
            base["refined128_rgb_v22"],
            base["selected64"],
            base["alpha_coverage128"],
            base["local_palette_accepted128_v22"],
        )
        threshold = (
            self.admission_threshold
            if admission_threshold is None
            else float(admission_threshold)
        )
        accepted_patch = (
            proposal["predicted_palette_gain_patch_v24"] >= threshold
        )
        accepted = F.interpolate(
            accepted_patch[:, None].float(),
            size=(128, 128),
            mode="nearest",
        )[:, 0].bool()
        accepted = (
            accepted
            & base["local_palette_accepted128_v22"]
            & base["accepted_route128_v21"]
            & (base["alpha_coverage128"] >= 0.5)
        )
        selected_rgb = torch.where(
            accepted[:, None],
            base["refined128_rgb_v22"],
            base["selected128_rgb"],
        )
        return {
            **base,
            **proposal,
            "palette_gain_accepted_patch_v24": accepted_patch,
            "palette_gain_accepted128_v24": accepted,
            "selected128_rgb_v24": selected_rgb,
        }

    def decode128(self, outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.base_renderer.base_renderer.base_renderer._decode_rgb(
            outputs["selected128_rgb_v24"],
            outputs["alpha_coverage128"],
        )

    def decode_palette128(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.base_renderer.decode128(outputs)

    @torch.inference_mode()
    def predict(
        self, reference: torch.Tensor, resolution: int = 128
    ) -> torch.Tensor:
        if resolution in (32, 64):
            return self.base_renderer.predict(reference, resolution=resolution)
        if resolution != 128:
            raise ValueError("v2.4 supports 32px, 64px, and 128px output")
        return self.decode128(self(reference))

