"""v1.6 guarded high-frequency refinement over adaptive kernels."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_kernel import AdaptiveKernelRenderer64
from .residual_selector import PatchSelector64


class HybridFrequencyHead(nn.Module):
    """Predict bounded signed edge/detail corrections and patch confidence."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 16,
        expert_channels: int = 64,
        max_delta: float = 12.0,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        if 64 % patch_size:
            raise ValueError("patch_size must divide 64")
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        input_channels = projection_channels + 11
        self.local = self._branch(
            input_channels, expert_channels, dilation=1
        )
        self.edge = self._branch(
            input_channels, expert_channels, dilation=2
        )
        self.context = self._branch(
            input_channels, expert_channels, dilation=4
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(
                expert_channels * 3,
                expert_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, expert_channels),
            nn.SiLU(),
            nn.Conv2d(
                expert_channels,
                expert_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, expert_channels),
            nn.SiLU(),
        )
        self.delta_output = nn.Conv2d(expert_channels, 3, 1)
        self.gate_output = nn.Conv2d(expert_channels, 2, 1)
        self.difficulty_output = nn.Conv2d(expert_channels, 1, 1)
        nn.init.zeros_(self.delta_output.weight)
        nn.init.zeros_(self.delta_output.bias)
        nn.init.zeros_(self.gate_output.weight)
        with torch.no_grad():
            self.gate_output.bias.copy_(torch.tensor([2.0, -2.0]))
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)
        self.max_delta = float(max_delta)
        self.patch_size = int(patch_size)

    @staticmethod
    def _branch(
        input_channels: int,
        hidden_channels: int,
        *,
        dilation: int,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                input_channels,
                hidden_channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(),
        )

    @staticmethod
    def _high_pass(rgb: torch.Tensor) -> torch.Tensor:
        normalized = rgb.float() / 127.5 - 1.0
        return normalized - F.avg_pool2d(
            normalized, 3, 1, 1
        )

    def forward(
        self,
        hidden: torch.Tensor,
        base_rgb: torch.Tensor,
        kernel_rgb: torch.Tensor,
        production_rgb: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        features = torch.cat(
            (
                self.hidden_projection(hidden),
                base_rgb.float() / 127.5 - 1.0,
                (kernel_rgb - base_rgb) / 32.0,
                self._high_pass(base_rgb),
                PatchSelector64._guide_edge(guide_rgb),
                alpha_coverage[:, None],
            ),
            dim=1,
        )
        fused = self.fusion(
            torch.cat(
                (
                    self.local(features),
                    self.edge(features),
                    self.context(features),
                ),
                dim=1,
            )
        )
        delta = self.delta_output(fused).tanh() * self.max_delta
        patch_features = F.avg_pool2d(
            fused, self.patch_size, self.patch_size
        )
        route_logits = self.gate_output(patch_features)
        difficulty = F.softplus(
            self.difficulty_output(patch_features)
        )[:, 0]
        return {
            "frequency_delta": delta,
            "frequency_route_logits_patch": route_logits,
            "predicted_frequency_difficulty_patch": difficulty,
            "frequency_support": self._high_pass(production_rgb)
            .abs()
            .mean(dim=1),
        }


class HybridFrequencyRenderer64(nn.Module):
    """Frozen conservative v1.5 plus a guarded signed detail expert."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        projection_channels: int = 16,
        expert_channels: int = 64,
        max_rgb_delta: float = 12.0,
        patch_size: int = 4,
        route_threshold: float = 0.5,
        noncircular_route_threshold: float | None = None,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = AdaptiveKernelRenderer64.from_config(
            base_renderer_config
        )
        compact = base_renderer_config["base_renderer"]
        hierarchy = compact["hierarchy"]
        hidden_channels = int(
            hierarchy.get("hidden_channels64", 192)
        )
        self.frequency_expert = HybridFrequencyHead(
            hidden_channels,
            projection_channels=projection_channels,
            expert_channels=expert_channels,
            max_delta=max_rgb_delta,
            patch_size=patch_size,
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
    ) -> HybridFrequencyRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v16 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            projection_channels=int(
                config.get("projection_channels", 16)
            ),
            expert_channels=int(config.get("expert_channels", 64)),
            max_rgb_delta=float(config.get("max_rgb_delta", 12.0)),
            patch_size=int(config.get("patch_size", 4)),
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

    def train(self, mode: bool = True) -> HybridFrequencyRenderer64:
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
        expert = self.frequency_expert(
            base["hidden64"],
            base["selected_rgb"],
            base["kernel_rgb"],
            base["v1.3.1_rgb"],
            base["guide_rgb"],
            base["alpha_coverage"],
        )
        raw_rgb = (
            base["selected_rgb"] + expert["frequency_delta"]
        ).clamp(0.0, 255.0)
        probabilities = (
            expert["frequency_route_logits_patch"]
            .float()
            .softmax(dim=1)
        )
        edit_probability = probabilities[:, 1]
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
                        dtype=edit_probability.dtype,
                    ),
                    torch.full_like(
                        route,
                        self.route_threshold,
                        dtype=edit_probability.dtype,
                    ),
                )
        else:
            threshold = route_threshold
        if isinstance(threshold, torch.Tensor):
            threshold = threshold.to(
                device=edit_probability.device,
                dtype=edit_probability.dtype,
            ).reshape(-1, 1, 1)
        edit_patch = edit_probability >= threshold
        edit_mask = F.interpolate(
            edit_patch[:, None].float(),
            size=(64, 64),
            mode="nearest",
        )[:, 0].bool()
        selected_rgb = (
            base["selected_rgb"]
            + expert["frequency_delta"] * edit_mask[:, None]
        ).clamp(0.0, 255.0)
        return {
            **base,
            **expert,
            "v1.5_safe_rgb": base["selected_rgb"],
            "raw_frequency_rgb": raw_rgb,
            "frequency_edit_probability_patch": edit_probability,
            "frequency_edit_patch": edit_patch,
            "frequency_edit_mask": edit_mask,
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
            outputs["v1.5_safe_rgb"], outputs["alpha_coverage"]
        )

    def decode_production(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["v1.3.1_rgb"], outputs["alpha_coverage"]
        )

    def decode_raw(
        self, outputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._decode_rgb(
            outputs["raw_frequency_rgb"],
            outputs["alpha_coverage"],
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
            raise ValueError("v1.6 supports only 32px and 64px output")
        return self.decode64(self(reference))
