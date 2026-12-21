"""v1.5 constrained content-adaptive reference resampling."""

# The learned kernel resamples the reference around each output pixel.

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .compact_renderer import CompactRenderer64


class AdaptiveKernelHead(nn.Module):
    """Predict separable positive kernels and coherent patch routes."""

    def __init__(
        self,
        hidden_channels: int,
        projection_channels: int = 16,
        kernel_channels: int = 64,
        kernel_support: int = 18,
        kernel_stride: int = 16,
        patch_size: int = 4,
        nearest_candidate: bool = False,
    ) -> None:
        super().__init__()
        if kernel_support < kernel_stride:
            raise ValueError("kernel_support must be >= kernel_stride")
        # Split the extra filter support evenly across both sides of the sample.
        if (kernel_support - kernel_stride) % 2:
            raise ValueError(
                "kernel_support - kernel_stride must be even"
            )
        # Each routing patch must cover a whole number of output cells.
        if 64 % patch_size:
            raise ValueError("patch_size must divide 64")
        self.kernel_support = int(kernel_support)
        self.kernel_stride = int(kernel_stride)
        self.kernel_padding = (
            self.kernel_support - self.kernel_stride
        ) // 2
        self.patch_size = int(patch_size)
        self.nearest_candidate = bool(nearest_candidate)
        self.hidden_projection = nn.Conv2d(
            hidden_channels, projection_channels, 1
        )
        # Include the extra guide channels only when nearest sampling is available.
        guide_channels = 10 if self.nearest_candidate else 7
        self.trunk = nn.Sequential(
            nn.Conv2d(
                projection_channels + guide_channels,
                kernel_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, kernel_channels),
            nn.SiLU(),
            nn.Conv2d(
                kernel_channels,
                kernel_channels,
                3,
                padding=1,
            ),
            nn.GroupNorm(1, kernel_channels),
            nn.SiLU(),
        )
        # Predict one row and one column of weights per output pixel.
        self.kernel_output = nn.Conv2d(
            kernel_channels, self.kernel_support * 2, 1
        )
        candidate_count = 4 if self.nearest_candidate else 3
        self.route_output = nn.Conv2d(
            kernel_channels, candidate_count, 1
        )
        self.difficulty_output = nn.Conv2d(kernel_channels, 1, 1)
        nn.init.zeros_(self.kernel_output.weight)
        nn.init.zeros_(self.kernel_output.bias)
        nn.init.zeros_(self.route_output.weight)
        with torch.no_grad():
            # Bias the initial router towards the existing render.
            route_bias = torch.full((candidate_count,), -1.0)
            route_bias[0] = 2.0
            self.route_output.bias.copy_(route_bias)
        nn.init.zeros_(self.difficulty_output.weight)
        nn.init.zeros_(self.difficulty_output.bias)
        # Keep this non-persistent analytic prior materialized during meta-device
        # checkpoint construction; it is intentionally absent from state_dict.
        prior = torch.full((self.kernel_support,), -8.0, device="cpu")
        # Centre the initial sampling window on the source footprint.
        start = self.kernel_padding
        prior[start : start + self.kernel_stride] = 0.0
        self.register_buffer(
            "axis_prior_logits",
            prior.reshape(1, -1, 1, 1),
            persistent=False,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        base_rgb: torch.Tensor,
        guide_rgb: torch.Tensor,
        alpha_coverage: torch.Tensor,
        nearest_rgb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Combine the guide with the features that produced the base image.
        inputs = [
            self.hidden_projection(hidden),
            base_rgb.float() / 127.5 - 1.0,
            guide_rgb.float() / 127.5 - 1.0,
            alpha_coverage[:, None],
        ]
        if self.nearest_candidate:
            if nearest_rgb is None:
                raise ValueError(
                    "nearest-aware kernel head requires nearest_rgb"
                )
            inputs.append(nearest_rgb.float() / 127.5 - 1.0)
        features = torch.cat(inputs, dim=1)
        trunk = self.trunk(features)
        axis_logits = self.kernel_output(trunk)
        # Predict separate weights for each axis to keep the filter small.
        horizontal_logits, vertical_logits = axis_logits.chunk(2, dim=1)
        horizontal = (
            horizontal_logits + self.axis_prior_logits
        ).float().softmax(dim=1)
        vertical = (
            vertical_logits + self.axis_prior_logits
        ).float().softmax(dim=1)
        # Average features within a patch before choosing its source.
        patch_features = F.avg_pool2d(
            trunk, self.patch_size, self.patch_size
        )
        route_logits = self.route_output(patch_features)
        difficulty = F.softplus(
            self.difficulty_output(patch_features)
        )[:, 0]
        return {
            "kernel_horizontal": horizontal,
            "kernel_vertical": vertical,
            "kernel_route_logits_patch": route_logits,
            "predicted_difficulty_patch": difficulty,
        }


class AdaptiveKernelRenderer64(nn.Module):
    """Frozen v1.3.1 plus constrained adaptive reference kernels."""

    max_resolution = 64

    def __init__(
        self,
        base_renderer_config: Mapping[str, object],
        projection_channels: int = 16,
        kernel_channels: int = 64,
        kernel_support: int = 18,
        kernel_stride: int = 16,
        patch_size: int = 4,
        nearest_candidate: bool = False,
        route_threshold: float = 0.5,
        noncircular_route_threshold: float | None = None,
        freeze_base_renderer: bool = True,
    ) -> None:
        super().__init__()
        self.base_renderer = CompactRenderer64.from_config(
            base_renderer_config
        )
        # Read the hidden width from the embedded hierarchy.
        hierarchy = base_renderer_config["hierarchy"]
        hidden_channels = int(
            hierarchy.get("hidden_channels64", 192)
        )
        self.kernel_head = AdaptiveKernelHead(
            hidden_channels,
            projection_channels=projection_channels,
            kernel_channels=kernel_channels,
            kernel_support=kernel_support,
            kernel_stride=kernel_stride,
            patch_size=patch_size,
            nearest_candidate=nearest_candidate,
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
    ) -> AdaptiveKernelRenderer64:
        base = config.get("base_renderer")
        if not isinstance(base, Mapping):
            raise TypeError(
                "hierarchical64_v15 config requires base_renderer"
            )
        return cls(
            base_renderer_config=base,
            projection_channels=int(
                config.get("projection_channels", 16)
            ),
            kernel_channels=int(config.get("kernel_channels", 64)),
            kernel_support=int(config.get("kernel_support", 18)),
            kernel_stride=int(config.get("kernel_stride", 16)),
            patch_size=int(config.get("patch_size", 4)),
            nearest_candidate=bool(
                config.get("nearest_candidate", False)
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

    def _sample_reference(
        self,
        reference: torch.Tensor,
        horizontal: torch.Tensor,
        vertical: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (
            (reference[:, :3].float() + 1.0) * 127.5
        ).clamp(0.0, 255.0)
        # Opaque RGB inputs need a full mask for the weighted average.
        alpha = (
            reference[:, 3:4].float().clamp(0.0, 1.0)
            if reference.shape[1] >= 4
            else torch.ones_like(reference[:, :1])
        )
        # Weight colours by opacity so hidden RGB cannot bleed into the sample.
        premultiplied = torch.cat((rgb * alpha, alpha), dim=1)
        support = self.kernel_head.kernel_support
        # Lay out one source neighbourhood per output location.
        patches = F.unfold(
            premultiplied,
            kernel_size=support,
            padding=self.kernel_head.kernel_padding,
            stride=self.kernel_head.kernel_stride,
        )
        # A misplaced stride would shift every sample on the output grid.
        if patches.shape[-1] != 64 * 64:
            raise ValueError(
                "adaptive kernel geometry must produce 64x64 cells; "
                f"got {patches.shape[-1]} cells"
            )
        # Keep the two spatial axes separate until the filter is applied.
        patches = patches.reshape(
            reference.shape[0], 4, support, support, 64, 64
        )
        # Combine the two sets of weights into a filter for each output pixel.
        kernel = (
            vertical[:, :, None]
            * horizontal[:, None, :]
        )
        sampled = (
            patches * kernel[:, None]
        ).sum(dim=(2, 3))
        # The filtered alpha tells us how much visible colour contributed.
        sampled_alpha = sampled[:, 3].clamp(0.0, 1.0)
        # Undo the alpha weighting after filtering.
        sampled_rgb = (
            sampled[:, :3]
            / sampled_alpha[:, None].clamp_min(1e-4)
        ).clamp(0.0, 255.0)
        sampled_rgb = torch.where(
            sampled_alpha[:, None] > 1e-4,
            sampled_rgb,
            torch.zeros_like(sampled_rgb),
        )
        return sampled_rgb, sampled_alpha

    @staticmethod
    def _select_candidates(
        candidates: torch.Tensor, route: torch.Tensor
    ) -> torch.Tensor:
        # Expand the route index across channels so RGB comes from one source.
        index = route[:, None, None].expand(-1, 1, 3, -1, -1)
        return candidates.gather(1, index).squeeze(1)

    @staticmethod
    def _nearest_rgb(reference: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(
            reference[:, :3],
            size=(64, 64),
            mode="nearest-exact",
        )
        return ((resized + 1.0) * 127.5).round().clamp(0, 255)

    @staticmethod
    def candidate_tensor(
        outputs: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        candidates = [
            outputs["v1.3.1_rgb"],
            outputs["area_rgb"],
            outputs["kernel_rgb"],
        ]
        # Preserve the trained candidate order when the optional source is present.
        if "nearest_rgb" in outputs:
            candidates.append(outputs["nearest_rgb"])
        return torch.stack(candidates, dim=1)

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
        nearest_rgb = (
            self._nearest_rgb(reference)
            if self.kernel_head.nearest_candidate
            else None
        )
        head = self.kernel_head(
            base["hidden64"],
            base["selected_rgb"],
            base["guide_rgb"],
            base["alpha_coverage"],
            nearest_rgb,
        )
        kernel_rgb, kernel_alpha = self._sample_reference(
            reference,
            head["kernel_horizontal"],
            head["kernel_vertical"],
        )
        route_probabilities_patch = (
            head["kernel_route_logits_patch"].float().softmax(dim=1)
        )
        # Rank the alternatives separately from the fallback.
        nonbase_probability, nonbase_index = (
            route_probabilities_patch[:, 1:].max(dim=1)
        )
        threshold: float | torch.Tensor
        if route_threshold is None:
            threshold = self.route_threshold
            if self.noncircular_route_threshold is not None:
                # Use the silhouette route to pick a threshold for each image.
                route = base["noncircular_route"]
                threshold = torch.where(
                    route,
                    torch.full_like(
                        route,
                        self.noncircular_route_threshold,
                        dtype=nonbase_probability.dtype,
                    ),
                    torch.full_like(
                        route,
                        self.route_threshold,
                        dtype=nonbase_probability.dtype,
                    ),
                )
        else:
            threshold = route_threshold
        if isinstance(threshold, torch.Tensor):
            # Broadcast per-image thresholds over the patch grid.
            threshold = threshold.to(
                device=nonbase_probability.device,
                dtype=nonbase_probability.dtype,
            ).reshape(-1, 1, 1)
        route_patch = torch.where(
            nonbase_probability >= threshold,
            nonbase_index + 1,
            torch.zeros_like(nonbase_index),
        )
        # Give every pixel in the patch the same route.
        route = F.interpolate(
            route_patch[:, None].float(),
            size=(64, 64),
            mode="nearest",
        )[:, 0].long()
        candidate_outputs = {
            "v1.3.1_rgb": base["selected_rgb"].float(),
            "area_rgb": base["guide_rgb"].float(),
            "kernel_rgb": kernel_rgb,
        }
        if nearest_rgb is not None:
            candidate_outputs["nearest_rgb"] = nearest_rgb
        candidates = self.candidate_tensor(candidate_outputs)
        selected_rgb = self._select_candidates(candidates, route)
        # Entropy records how spread out the route probabilities are.
        entropy = -(
            head["kernel_horizontal"]
            * head["kernel_horizontal"].clamp_min(1e-8).log()
        ).sum(dim=1) - (
            head["kernel_vertical"]
            * head["kernel_vertical"].clamp_min(1e-8).log()
        ).sum(dim=1)
        entropy = entropy / (
            2.0 * math.log(self.kernel_head.kernel_support)
        )
        return {
            **base,
            **head,
            "v1.3.1_rgb": base["selected_rgb"],
            "area_rgb": base["guide_rgb"].float(),
            "kernel_rgb": kernel_rgb,
            **(
                {"nearest_rgb": nearest_rgb}
                if nearest_rgb is not None
                else {}
            ),
            "kernel_alpha_coverage": kernel_alpha,
            "kernel_route_probabilities_patch": (
                route_probabilities_patch
            ),
            "kernel_route_probability_patch": nonbase_probability,
            "kernel_route_patch": route_patch,
            "kernel_route": route,
            "kernel_edit_mask": route != 0,
            "kernel_entropy": entropy,
            "selected_rgb": selected_rgb,
        }

    @staticmethod
    def _decode_rgb(
        rgb: torch.Tensor, alpha_coverage: torch.Tensor
    ) -> torch.Tensor:
        # Convert coverage to binary alpha before clearing hidden colour.
        alpha = (alpha_coverage >= 0.5).long()
        rgb = rgb.round().clamp(0, 255).long() * alpha[:, None]
        return torch.cat((rgb, alpha[:, None]), dim=1)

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
            return self.base_renderer.predict(
                reference, resolution=32
            )
        if resolution != 64:
            raise ValueError("v1.5 supports only 32px and 64px output")
        return self.decode64(self(reference))
