"""Hierarchical native 32px -> 64px deterministic renderer."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .coarse_adapter import CoarseAdapter32To64
from .detail_encoder import ResidualBlock
from .deterministic import DeterministicRenderer32
from .pixel_head import FactorizedPixelHead


class HierarchicalRenderer64(nn.Module):
    """Frozen v0.9.1 design stage plus a learned native 64px renderer."""

    max_resolution = 64

    def __init__(
        self,
        renderer32_config: Mapping[str, object],
        hidden_channels: int = 192,
        decoder_blocks: int = 4,
        embedding_dim: int = 64,
        adapter_embedding_dim: int = 64,
        adapter_blocks: int = 2,
        edit_gate_hidden_channels: int = 0,
        guide_strength: float = 0.0,
        identity_bias: float = 4.0,
        rgb_edit_threshold: float = 0.5,
        alpha_edit_threshold: float = 0.5,
        coverage_alpha: bool = True,
        freeze_renderer32: bool = True,
    ) -> None:
        super().__init__()
        self.renderer32 = DeterministicRenderer32.from_config(
            renderer32_config
        )
        d64_channels = int(
            tuple(
                renderer32_config.get(
                    "encoder_channels", (32, 64, 96, 160, 256)
                )
            )[3]
        )
        self.reference64_projection = nn.Sequential(
            nn.Conv2d(d64_channels, hidden_channels, 1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )
        self.adapter32_64 = CoarseAdapter32To64(
            hidden_channels,
            embedding_channels=adapter_embedding_dim,
            blocks=adapter_blocks,
        )
        self.guide64_projection = nn.Sequential(
            nn.Conv2d(5, hidden_channels, 1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, 1),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )
        self.position64 = nn.Parameter(
            torch.empty(1, hidden_channels, 64, 64)
        )
        nn.init.normal_(self.position64, std=0.02)
        self.decoder64 = nn.Sequential(
            *[
                ResidualBlock(hidden_channels, hidden_channels)
                for _ in range(decoder_blocks)
            ]
        )
        self.pixel_head64 = FactorizedPixelHead(
            hidden_channels,
            embedding_dim,
            relative_colour=True,
            sparse_correction=True,
            edit_gate_hidden_channels=edit_gate_hidden_channels,
        )
        self.guide_strength = guide_strength
        self.identity_bias = identity_bias
        self.rgb_edit_threshold = rgb_edit_threshold
        self.alpha_edit_threshold = alpha_edit_threshold
        self.coverage_alpha = coverage_alpha
        self.freeze_renderer32 = freeze_renderer32
        if freeze_renderer32:
            self.freeze_design_stage()

    @classmethod
    def from_config(
        cls, config: Mapping[str, object]
    ) -> HierarchicalRenderer64:
        renderer32 = config.get("renderer32")
        if not isinstance(renderer32, Mapping):
            raise TypeError(
                "hierarchical64 config requires a renderer32 mapping"
            )
        return cls(
            renderer32_config=renderer32,
            hidden_channels=int(config.get("hidden_channels64", 192)),
            decoder_blocks=int(config.get("decoder_blocks64", 4)),
            embedding_dim=int(config.get("embedding_dim64", 64)),
            adapter_embedding_dim=int(
                config.get("adapter_embedding_dim", 64)
            ),
            adapter_blocks=int(config.get("adapter_blocks", 2)),
            edit_gate_hidden_channels=int(
                config.get("edit_gate_hidden_channels64", 0)
            ),
            guide_strength=float(config.get("guide_strength64", 0.0)),
            identity_bias=float(config.get("identity_bias64", 4.0)),
            rgb_edit_threshold=float(
                config.get("rgb_edit_threshold64", 0.5)
            ),
            alpha_edit_threshold=float(
                config.get("alpha_edit_threshold64", 0.5)
            ),
            coverage_alpha=bool(config.get("coverage_alpha64", True)),
            freeze_renderer32=bool(config.get("freeze_renderer32", True)),
        )

    def freeze_design_stage(self) -> None:
        self.renderer32.eval()
        for parameter in self.renderer32.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> HierarchicalRenderer64:
        super().train(mode)
        # Evaluation already propagated to every frozen child.
        if not mode:
            return self
        if self.freeze_renderer32:
            self.renderer32.eval()
        return self

    def load_renderer32_state(
        self, state: Mapping[str, torch.Tensor]
    ) -> None:
        self.renderer32.load_state_dict(state, strict=True)
        if self.freeze_renderer32:
            self.freeze_design_stage()

    @staticmethod
    def _guides64(
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb = F.interpolate(
            reference[:, :3],
            size=(64, 64),
            mode="area",
        )
        guide_rgb = ((rgb + 1.0) * 127.5).round().clamp(0, 255).long()
        if reference.shape[1] < 4:
            alpha_coverage = torch.ones(
                reference.shape[0],
                64,
                64,
                device=reference.device,
                dtype=reference.dtype,
            )
        else:
            alpha_coverage = F.interpolate(
                reference[:, 3:4].float(),
                size=(64, 64),
                mode="area",
            )[:, 0]
        guide_alpha = (alpha_coverage >= 0.5).long()
        return guide_rgb, guide_alpha, alpha_coverage

    def _design_features(
        self, reference: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        context = torch.no_grad() if self.freeze_renderer32 else torch.enable_grad()
        with context:
            details = self.renderer32.encoder(reference[:, :3])
            f32 = self.renderer32.pyramid(
                {"d32": details["d32"]}
            )["f32"]
            logits32 = self.renderer32(
                reference,
                encoded_f32=f32,
            )
            pixels32 = self.renderer32.decode(logits32)
        return details, pixels32

    def features64(
        self,
        reference: torch.Tensor,
        *,
        condition32: torch.Tensor | None = None,
        condition32_teacher_mask: torch.Tensor | None = None,
        coarse_keep_mask: torch.Tensor | None = None,
        use_coarse: bool = True,
    ) -> dict[str, torch.Tensor]:
        details, predicted32 = self._design_features(reference)
        if condition32 is None:
            pixels32 = predicted32
        elif condition32_teacher_mask is None:
            pixels32 = condition32
        else:
            teacher = condition32_teacher_mask.bool().reshape(-1, 1, 1, 1)
            pixels32 = torch.where(teacher, condition32, predicted32)
        reference64 = self.reference64_projection(details["d64"])
        coarse64 = self.adapter32_64(pixels32)
        if coarse_keep_mask is not None:
            coarse64 = coarse64 * coarse_keep_mask.reshape(
                -1, 1, 1, 1
            ).to(coarse64.dtype)
        if not use_coarse:
            coarse64 = torch.zeros_like(coarse64)
        guide_rgb, guide_alpha, alpha_coverage = self._guides64(reference)
        guide_features = torch.cat(
            (
                guide_rgb.float() / 127.5 - 1.0,
                guide_alpha[:, None].float(),
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        guide64 = self.guide64_projection(guide_features)
        hidden = self.fusion(
            torch.cat((reference64, coarse64, guide64), dim=1)
        )
        hidden = self.decoder64(hidden + self.position64)
        return {
            "alpha_coverage": alpha_coverage,
            "reference128": details["d128"],
            "prediction32": predicted32,
            "condition32": pixels32,
            "coarse64": coarse64,
            "hidden64": hidden,
            "reference64": reference64,
            "guide64": guide64,
            "guide_rgb": guide_rgb,
            "guide_alpha": guide_alpha,
        }

    def forward(
        self,
        reference: torch.Tensor,
        target64: torch.Tensor | None = None,
        *,
        condition32: torch.Tensor | None = None,
        condition32_teacher_mask: torch.Tensor | None = None,
        coarse_keep_mask: torch.Tensor | None = None,
        use_coarse: bool = True,
    ) -> dict[str, torch.Tensor]:
        features = self.features64(
            reference,
            condition32=condition32,
            condition32_teacher_mask=condition32_teacher_mask,
            coarse_keep_mask=coarse_keep_mask,
            use_coarse=use_coarse,
        )
        outputs = self.pixel_head64(
            features["hidden64"],
            target64,
            guide_rgb=features["guide_rgb"],
            guide_alpha=features["guide_alpha"],
            gate_hidden=features["hidden64"],
            guide_strength=self.guide_strength,
            identity_bias=self.identity_bias,
        )
        outputs.update(features)
        return outputs

    def decode64(self, logits: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.pixel_head64.decode(
            logits,
            rgb_edit_threshold=self.rgb_edit_threshold,
            alpha_edit_threshold=self.alpha_edit_threshold,
        )
        if not self.coverage_alpha:
            return output
        alpha = (
            logits["alpha_coverage"] >= 0.5
        ).long()
        return torch.cat((output[:, :3], alpha[:, None]), dim=1)

    @torch.inference_mode()
    def predict(
        self,
        reference: torch.Tensor,
        resolution: int = 64,
    ) -> torch.Tensor:
        if resolution == 32:
            return self.renderer32.predict(reference)
        if resolution != 64:
            raise ValueError("v1.0 supports only 32px and 64px output")
        return self.decode64(self(reference))
