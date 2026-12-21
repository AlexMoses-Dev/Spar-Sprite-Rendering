"""One-pass learned baseline for native 32x32 output."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .detail_encoder import DetailEncoder, ResidualBlock
from .feature_pyramid import FeaturePyramid
from .pixel_head import FactorizedPixelHead


class DeterministicRenderer32(nn.Module):
    resolution = 32

    def __init__(
        self,
        encoder_channels: Sequence[int] = (32, 64, 96, 160, 256),
        hidden_channels: int = 384,
        decoder_blocks: int = 8,
        embedding_dim: int = 64,
        downsample: str = "blurpool",
        guide_method: str = "none",
        guide_strength: float = 0.0,
        relative_colour: bool = False,
        identity_bias: float = 0.0,
        sparse_correction: bool = False,
        reference_alpha: bool = False,
        rgb_edit_threshold: float = 0.5,
        alpha_edit_threshold: float = 0.5,
        teacher_forcing: bool = True,
        local_palette_selection: bool = False,
        rgb_source_margin: float = 0.0,
        hierarchical_palette_selection: bool = False,
        rgb_source_edit_threshold: float = 0.5,
        robust_palette_selection: bool = False,
        robust_rgb_source_edit_threshold: float = 0.5,
        robust_grid_tolerance: float = 1e-6,
        robust_structure: bool = False,
        robust_structure_channels: int = 96,
        robust_structure_blocks: int = 3,
        robust_structure_identity_bias: float = 8.0,
        robust_structure_blend: float = 1.0,
        structure_grid_mae_threshold: float = 0.025,
        structure_high_frequency_threshold: float = 0.009,
        bounded_feature_warp: bool = False,
        warp_blocks: int = 2,
        warp_max_pixels: float = 3.0,
        warp_edit_threshold: float = 0.5,
        continuous_colour_refine: bool = False,
        refine_blocks: int = 2,
        refine_max_delta: float = 64.0,
        refine_edit_threshold: float = 0.5,
        refine_scale: float = 1.0,
        global_palette_refine: bool = False,
        global_palette_channels: int = 32,
        global_context_channels: int = 48,
        global_refine_blocks: int = 2,
        global_refine_max_delta: float = 64.0,
        global_refine_scale: float = 1.0,
        global_refine_edit_threshold: float = 0.0,
        global_palette_temperature: float = 1.0,
        semantic_region_refine: bool = False,
        semantic_context_channels: int = 48,
        semantic_refine_blocks: int = 3,
        semantic_refine_max_delta: float = 96.0,
        semantic_refine_scale: float = 1.0,
        semantic_refine_edit_threshold: float = 0.0,
        noncircular_expert: bool = False,
        noncircular_route_threshold: float = 0.11,
        noncircular_bbox_threshold: float = 0.0,
        routed_alpha_coverage: bool = False,
        alpha_coverage_threshold: float = 0.5,
        alpha_coverage_residual_margin: float = 0.0,
    ) -> None:
        super().__init__()
        if guide_method not in {"none", "nearest", "area", "bilinear"}:
            raise ValueError(
                "guide_method must be 'none', 'nearest', 'area', or 'bilinear'"
            )
        self.encoder = DetailEncoder(encoder_channels, downsample)
        self.pyramid = FeaturePyramid(
            {"d32": self.encoder.output_channels["d32"]}, hidden_channels
        )
        self.position = nn.Parameter(torch.empty(1, hidden_channels, 32, 32))
        nn.init.normal_(self.position, std=0.02)
        self.decoder = nn.Sequential(
            *[ResidualBlock(hidden_channels, hidden_channels) for _ in range(decoder_blocks)]
        )
        self.pixel_head = FactorizedPixelHead(
            hidden_channels,
            embedding_dim,
            relative_colour=relative_colour,
            sparse_correction=sparse_correction,
        )
        self.guide_method = guide_method
        self.guide_strength = guide_strength
        self.relative_colour = relative_colour
        self.identity_bias = identity_bias
        self.sparse_correction = sparse_correction
        self.reference_alpha = reference_alpha
        self.rgb_edit_threshold = rgb_edit_threshold
        self.alpha_edit_threshold = alpha_edit_threshold
        self.teacher_forcing = teacher_forcing
        self.local_palette_selection = local_palette_selection
        self.rgb_source_margin = rgb_source_margin
        self.hierarchical_palette_selection = hierarchical_palette_selection
        self.rgb_source_edit_threshold = rgb_source_edit_threshold
        self.robust_palette_selection = robust_palette_selection
        self.robust_rgb_source_edit_threshold = robust_rgb_source_edit_threshold
        self.robust_grid_tolerance = robust_grid_tolerance
        self.robust_structure = robust_structure
        self.robust_structure_identity_bias = robust_structure_identity_bias
        if not 0.0 <= robust_structure_blend <= 1.0:
            raise ValueError("robust_structure_blend must lie in [0,1]")
        self.robust_structure_blend = robust_structure_blend
        self.structure_grid_mae_threshold = structure_grid_mae_threshold
        self.structure_high_frequency_threshold = (
            structure_high_frequency_threshold
        )
        self.bounded_feature_warp = bounded_feature_warp
        self.warp_max_pixels = warp_max_pixels
        self.warp_edit_threshold = warp_edit_threshold
        self.continuous_colour_refine = continuous_colour_refine
        self.refine_max_delta = refine_max_delta
        self.refine_edit_threshold = refine_edit_threshold
        if not 0.0 <= refine_scale <= 2.0:
            raise ValueError("refine_scale must lie in [0,2]")
        self.refine_scale = refine_scale
        self.global_palette_refine = global_palette_refine
        self.global_refine_max_delta = global_refine_max_delta
        if not 0.0 <= global_refine_scale <= 2.0:
            raise ValueError("global_refine_scale must lie in [0,2]")
        self.global_refine_scale = global_refine_scale
        self.global_refine_edit_threshold = global_refine_edit_threshold
        if global_palette_temperature <= 0:
            raise ValueError("global_palette_temperature must be positive")
        self.global_palette_temperature = global_palette_temperature
        self.semantic_region_refine = semantic_region_refine
        self.semantic_refine_max_delta = semantic_refine_max_delta
        if not 0.0 <= semantic_refine_scale <= 2.0:
            raise ValueError("semantic_refine_scale must lie in [0,2]")
        self.semantic_refine_scale = semantic_refine_scale
        self.semantic_refine_edit_threshold = semantic_refine_edit_threshold
        self.noncircular_expert = noncircular_expert
        self.noncircular_route_threshold = noncircular_route_threshold
        if not 0.0 <= noncircular_bbox_threshold <= 1.0:
            raise ValueError("noncircular_bbox_threshold must lie in [0,1]")
        self.noncircular_bbox_threshold = noncircular_bbox_threshold
        self.routed_alpha_coverage = routed_alpha_coverage
        if not 0.0 <= alpha_coverage_threshold <= 1.0:
            raise ValueError("alpha_coverage_threshold must lie in [0,1]")
        self.alpha_coverage_threshold = alpha_coverage_threshold
        if not 0.0 <= alpha_coverage_residual_margin <= 0.5:
            raise ValueError("alpha_coverage_residual_margin must lie in [0,0.5]")
        self.alpha_coverage_residual_margin = alpha_coverage_residual_margin
        self.guide_projection = (
            nn.Conv2d(6, hidden_channels, 1) if sparse_correction else None
        )
        if self.guide_projection is not None:
            nn.init.zeros_(self.guide_projection.weight)
            nn.init.zeros_(self.guide_projection.bias)
        self.local_palette_projection = (
            nn.Conv2d(64, hidden_channels, 1)
            if local_palette_selection
            else None
        )
        self.rgb_source_logits = (
            nn.Conv2d(hidden_channels, 18, 1)
            if local_palette_selection and not hierarchical_palette_selection
            else None
        )
        self.rgb_source_edit_logits = (
            nn.Conv2d(hidden_channels, 2, 1)
            if hierarchical_palette_selection
            else None
        )
        self.rgb_source_choice_logits = (
            nn.Conv2d(hidden_channels, 17, 1)
            if hierarchical_palette_selection
            else None
        )
        self.robust_local_palette_projection = (
            nn.Conv2d(64, hidden_channels, 1)
            if robust_palette_selection
            else None
        )
        self.robust_rgb_source_edit_logits = (
            nn.Conv2d(hidden_channels, 2, 1)
            if robust_palette_selection
            else None
        )
        self.robust_rgb_source_choice_logits = (
            nn.Conv2d(hidden_channels, 17, 1)
            if robust_palette_selection
            else None
        )
        self.robust_structure_input = (
            nn.Conv2d(hidden_channels + 5, robust_structure_channels, 1)
            if robust_structure
            else None
        )
        self.robust_structure_spatial = (
            nn.Sequential(
                *[
                    ResidualBlock(
                        robust_structure_channels, robust_structure_channels
                    )
                    for _ in range(robust_structure_blocks)
                ]
            )
            if robust_structure
            else None
        )
        self.robust_structure_output = (
            nn.Conv2d(robust_structure_channels, hidden_channels, 1)
            if robust_structure
            else None
        )
        self.robust_structure_head = (
            FactorizedPixelHead(
                hidden_channels,
                embedding_dim,
                relative_colour=relative_colour,
                sparse_correction=False,
            )
            if robust_structure
            else None
        )
        self.robust_warp_spatial = (
            nn.Sequential(
                *[
                    ResidualBlock(
                        robust_structure_channels, robust_structure_channels
                    )
                    for _ in range(warp_blocks)
                ]
            )
            if bounded_feature_warp
            else None
        )
        self.robust_warp_flow = (
            nn.Conv2d(robust_structure_channels, 2, 3, padding=1)
            if bounded_feature_warp
            else None
        )
        self.robust_warp_rgb_edit = (
            nn.Conv2d(robust_structure_channels, 2, 1)
            if bounded_feature_warp
            else None
        )
        self.robust_refine_input = (
            nn.Conv2d(robust_structure_channels + 6, robust_structure_channels, 1)
            if continuous_colour_refine
            else None
        )
        self.robust_refine_spatial = (
            nn.Sequential(
                *[
                    ResidualBlock(
                        robust_structure_channels, robust_structure_channels
                    )
                    for _ in range(refine_blocks)
                ]
            )
            if continuous_colour_refine
            else None
        )
        self.robust_refine_delta = (
            nn.Conv2d(robust_structure_channels, 3, 3, padding=1)
            if continuous_colour_refine
            else None
        )
        self.robust_refine_rgb_edit = (
            nn.Conv2d(robust_structure_channels, 2, 1)
            if continuous_colour_refine
            else None
        )
        self.global_palette_query = (
            nn.Conv2d(robust_structure_channels, global_palette_channels, 1)
            if global_palette_refine
            else None
        )
        self.global_palette_key = (
            nn.Conv2d(robust_structure_channels, global_palette_channels, 1)
            if global_palette_refine
            else None
        )
        self.global_palette_value = (
            nn.Conv2d(robust_structure_channels, global_context_channels, 1)
            if global_palette_refine
            else None
        )
        self.global_refine_input = (
            nn.Conv2d(
                robust_structure_channels + global_context_channels + 9,
                robust_structure_channels,
                1,
            )
            if global_palette_refine
            else None
        )
        self.global_refine_spatial = (
            nn.Sequential(
                *[
                    ResidualBlock(
                        robust_structure_channels, robust_structure_channels
                    )
                    for _ in range(global_refine_blocks)
                ]
            )
            if global_palette_refine
            else None
        )
        self.global_refine_delta = (
            nn.Conv2d(robust_structure_channels, 3, 3, padding=1)
            if global_palette_refine
            else None
        )
        self.global_refine_rgb_edit = (
            nn.Conv2d(robust_structure_channels, 2, 1)
            if global_palette_refine
            else None
        )
        self.semantic_refine_input = (
            nn.Conv2d(robust_structure_channels + 6, robust_structure_channels, 1)
            if semantic_region_refine
            else None
        )
        self.semantic_context = (
            nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            robust_structure_channels,
                            semantic_context_channels,
                            1,
                        ),
                        nn.GroupNorm(1, semantic_context_channels),
                        nn.SiLU(),
                        ResidualBlock(
                            semantic_context_channels,
                            semantic_context_channels,
                        ),
                    )
                    for _ in range(3)
                ]
            )
            if semantic_region_refine
            else None
        )
        self.semantic_fusion = (
            nn.Conv2d(
                robust_structure_channels + 3 * semantic_context_channels,
                robust_structure_channels,
                1,
            )
            if semantic_region_refine
            else None
        )
        self.semantic_refine_spatial = (
            nn.Sequential(
                *[
                    ResidualBlock(
                        robust_structure_channels,
                        robust_structure_channels,
                    )
                    for _ in range(semantic_refine_blocks)
                ]
            )
            if semantic_region_refine
            else None
        )
        self.semantic_refine_delta = (
            nn.Conv2d(robust_structure_channels, 3, 3, padding=1)
            if semantic_region_refine
            else None
        )
        self.semantic_refine_rgb_edit = (
            nn.Conv2d(robust_structure_channels, 2, 1)
            if semantic_region_refine
            else None
        )
        if self.local_palette_projection is not None:
            nn.init.zeros_(self.local_palette_projection.weight)
            nn.init.zeros_(self.local_palette_projection.bias)
        if self.rgb_source_logits is not None:
            nn.init.zeros_(self.rgb_source_logits.weight)
            with torch.no_grad():
                self.rgb_source_logits.bias.fill_(-2.0)
                self.rgb_source_logits.bias[0] = 2.0
        if self.rgb_source_edit_logits is not None:
            nn.init.zeros_(self.rgb_source_edit_logits.weight)
            with torch.no_grad():
                self.rgb_source_edit_logits.bias.copy_(torch.tensor([2.0, -2.0]))
        if self.rgb_source_choice_logits is not None:
            nn.init.zeros_(self.rgb_source_choice_logits.weight)
            nn.init.zeros_(self.rgb_source_choice_logits.bias)
        if self.robust_local_palette_projection is not None:
            nn.init.zeros_(self.robust_local_palette_projection.weight)
            nn.init.zeros_(self.robust_local_palette_projection.bias)
        if self.robust_rgb_source_edit_logits is not None:
            nn.init.zeros_(self.robust_rgb_source_edit_logits.weight)
            with torch.no_grad():
                self.robust_rgb_source_edit_logits.bias.copy_(
                    torch.tensor([2.0, -2.0])
                )
        if self.robust_rgb_source_choice_logits is not None:
            nn.init.zeros_(self.robust_rgb_source_choice_logits.weight)
            nn.init.zeros_(self.robust_rgb_source_choice_logits.bias)
        if self.robust_structure_output is not None:
            nn.init.zeros_(self.robust_structure_output.weight)
            nn.init.zeros_(self.robust_structure_output.bias)
        if self.robust_warp_flow is not None:
            nn.init.zeros_(self.robust_warp_flow.weight)
            nn.init.zeros_(self.robust_warp_flow.bias)
        if self.robust_warp_rgb_edit is not None:
            nn.init.zeros_(self.robust_warp_rgb_edit.weight)
            with torch.no_grad():
                self.robust_warp_rgb_edit.bias.copy_(torch.tensor([2.0, -2.0]))
        if self.robust_refine_delta is not None:
            nn.init.zeros_(self.robust_refine_delta.weight)
            nn.init.zeros_(self.robust_refine_delta.bias)
        if self.robust_refine_rgb_edit is not None:
            nn.init.zeros_(self.robust_refine_rgb_edit.weight)
            with torch.no_grad():
                self.robust_refine_rgb_edit.bias.copy_(torch.tensor([2.0, -2.0]))
        if self.global_refine_delta is not None:
            nn.init.zeros_(self.global_refine_delta.weight)
            nn.init.zeros_(self.global_refine_delta.bias)
        if self.global_refine_rgb_edit is not None:
            nn.init.zeros_(self.global_refine_rgb_edit.weight)
            with torch.no_grad():
                self.global_refine_rgb_edit.bias.copy_(torch.tensor([2.0, -2.0]))
        if self.semantic_refine_delta is not None:
            nn.init.zeros_(self.semantic_refine_delta.weight)
            nn.init.zeros_(self.semantic_refine_delta.bias)
        if self.semantic_refine_rgb_edit is not None:
            nn.init.zeros_(self.semantic_refine_rgb_edit.weight)
            with torch.no_grad():
                self.semantic_refine_rgb_edit.bias.copy_(
                    torch.tensor([2.0, -2.0])
                )
        if noncircular_expert:
            if (
                not sparse_correction
                or not robust_structure
                or not semantic_region_refine
                or self.pixel_head.alpha_edit_logits is None
                or self.robust_structure_head is None
            ):
                raise ValueError(
                    "noncircular_expert requires sparse, structure, and semantic branches"
                )
            self.noncircular_alpha_logits = copy.deepcopy(
                self.pixel_head.alpha_logits
            )
            self.noncircular_alpha_edit_logits = copy.deepcopy(
                self.pixel_head.alpha_edit_logits
            )
            self.noncircular_structure_alpha_logits = copy.deepcopy(
                self.robust_structure_head.alpha_logits
            )
            self.noncircular_semantic_refine_input = copy.deepcopy(
                self.semantic_refine_input
            )
            self.noncircular_semantic_context = copy.deepcopy(
                self.semantic_context
            )
            self.noncircular_semantic_fusion = copy.deepcopy(
                self.semantic_fusion
            )
            self.noncircular_semantic_refine_spatial = copy.deepcopy(
                self.semantic_refine_spatial
            )
            self.noncircular_semantic_refine_delta = copy.deepcopy(
                self.semantic_refine_delta
            )
            self.noncircular_semantic_refine_rgb_edit = copy.deepcopy(
                self.semantic_refine_rgb_edit
            )
            y, x = torch.meshgrid(
                torch.arange(32, dtype=torch.float32, device="cpu"),
                torch.arange(32, dtype=torch.float32, device="cpu"),
                indexing="ij",
            )
            circle = ((x - 15.5).square() + (y - 15.5).square()) <= 15.5**2
            self.register_buffer(
                "noncircular_circle_template", circle, persistent=True
            )
        else:
            self.noncircular_alpha_logits = None
            self.noncircular_alpha_edit_logits = None
            self.noncircular_structure_alpha_logits = None
            self.noncircular_semantic_refine_input = None
            self.noncircular_semantic_context = None
            self.noncircular_semantic_fusion = None
            self.noncircular_semantic_refine_spatial = None
            self.noncircular_semantic_refine_delta = None
            self.noncircular_semantic_refine_rgb_edit = None
            self.register_buffer(
                "noncircular_circle_template",
                torch.empty(0, dtype=torch.bool, device="cpu"),
                persistent=False,
            )
        if relative_colour and guide_method == "none":
            raise ValueError("relative_colour requires a colour guide")
        if sparse_correction and not reference_alpha:
            raise ValueError("sparse_correction requires reference_alpha")
        if hierarchical_palette_selection and not local_palette_selection:
            raise ValueError(
                "hierarchical_palette_selection requires local_palette_selection"
            )
        if robust_palette_selection and not hierarchical_palette_selection:
            raise ValueError(
                "robust_palette_selection requires hierarchical_palette_selection"
            )
        if bounded_feature_warp and not robust_structure:
            raise ValueError(
                "bounded_feature_warp requires robust_structure"
            )
        if continuous_colour_refine and not robust_structure:
            raise ValueError(
                "continuous_colour_refine requires robust_structure"
            )
        if global_palette_refine and not continuous_colour_refine:
            raise ValueError(
                "global_palette_refine requires continuous_colour_refine"
            )
        if semantic_region_refine and not continuous_colour_refine:
            raise ValueError(
                "semantic_region_refine requires continuous_colour_refine"
            )
        if routed_alpha_coverage and not noncircular_expert:
            raise ValueError(
                "routed_alpha_coverage requires the protected noncircular route"
            )

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DeterministicRenderer32:
        return cls(
            encoder_channels=tuple(config.get("encoder_channels", (32, 64, 96, 160, 256))),
            hidden_channels=int(config.get("hidden_channels", 384)),
            decoder_blocks=int(config.get("decoder_blocks", 8)),
            embedding_dim=int(config.get("embedding_dim", 64)),
            downsample=str(config.get("downsample", "blurpool")),
            guide_method=str(config.get("guide_method", "none")),
            guide_strength=float(config.get("guide_strength", 0.0)),
            relative_colour=bool(config.get("relative_colour", False)),
            identity_bias=float(config.get("identity_bias", 0.0)),
            sparse_correction=bool(config.get("sparse_correction", False)),
            reference_alpha=bool(config.get("reference_alpha", False)),
            rgb_edit_threshold=float(config.get("rgb_edit_threshold", 0.5)),
            alpha_edit_threshold=float(config.get("alpha_edit_threshold", 0.5)),
            teacher_forcing=bool(config.get("teacher_forcing", True)),
            local_palette_selection=bool(
                config.get("local_palette_selection", False)
            ),
            rgb_source_margin=float(config.get("rgb_source_margin", 0.0)),
            hierarchical_palette_selection=bool(
                config.get("hierarchical_palette_selection", False)
            ),
            rgb_source_edit_threshold=float(
                config.get("rgb_source_edit_threshold", 0.5)
            ),
            robust_palette_selection=bool(
                config.get("robust_palette_selection", False)
            ),
            robust_rgb_source_edit_threshold=float(
                config.get("robust_rgb_source_edit_threshold", 0.5)
            ),
            robust_grid_tolerance=float(
                config.get("robust_grid_tolerance", 1e-6)
            ),
            robust_structure=bool(config.get("robust_structure", False)),
            robust_structure_channels=int(
                config.get("robust_structure_channels", 96)
            ),
            robust_structure_blocks=int(
                config.get("robust_structure_blocks", 3)
            ),
            robust_structure_identity_bias=float(
                config.get("robust_structure_identity_bias", 8.0)
            ),
            robust_structure_blend=float(
                config.get("robust_structure_blend", 1.0)
            ),
            structure_grid_mae_threshold=float(
                config.get("structure_grid_mae_threshold", 0.025)
            ),
            structure_high_frequency_threshold=float(
                config.get("structure_high_frequency_threshold", 0.009)
            ),
            bounded_feature_warp=bool(
                config.get("bounded_feature_warp", False)
            ),
            warp_blocks=int(config.get("warp_blocks", 2)),
            warp_max_pixels=float(config.get("warp_max_pixels", 3.0)),
            warp_edit_threshold=float(
                config.get("warp_edit_threshold", 0.5)
            ),
            continuous_colour_refine=bool(
                config.get("continuous_colour_refine", False)
            ),
            refine_blocks=int(config.get("refine_blocks", 2)),
            refine_max_delta=float(config.get("refine_max_delta", 64.0)),
            refine_edit_threshold=float(
                config.get("refine_edit_threshold", 0.5)
            ),
            refine_scale=float(config.get("refine_scale", 1.0)),
            global_palette_refine=bool(
                config.get("global_palette_refine", False)
            ),
            global_palette_channels=int(
                config.get("global_palette_channels", 32)
            ),
            global_context_channels=int(
                config.get("global_context_channels", 48)
            ),
            global_refine_blocks=int(
                config.get("global_refine_blocks", 2)
            ),
            global_refine_max_delta=float(
                config.get("global_refine_max_delta", 64.0)
            ),
            global_refine_scale=float(
                config.get("global_refine_scale", 1.0)
            ),
            global_refine_edit_threshold=float(
                config.get("global_refine_edit_threshold", 0.0)
            ),
            global_palette_temperature=float(
                config.get("global_palette_temperature", 1.0)
            ),
            semantic_region_refine=bool(
                config.get("semantic_region_refine", False)
            ),
            semantic_context_channels=int(
                config.get("semantic_context_channels", 48)
            ),
            semantic_refine_blocks=int(
                config.get("semantic_refine_blocks", 3)
            ),
            semantic_refine_max_delta=float(
                config.get("semantic_refine_max_delta", 96.0)
            ),
            semantic_refine_scale=float(
                config.get("semantic_refine_scale", 1.0)
            ),
            semantic_refine_edit_threshold=float(
                config.get("semantic_refine_edit_threshold", 0.0)
            ),
            noncircular_expert=bool(
                config.get("noncircular_expert", False)
            ),
            noncircular_route_threshold=float(
                config.get("noncircular_route_threshold", 0.11)
            ),
            noncircular_bbox_threshold=float(
                config.get("noncircular_bbox_threshold", 0.0)
            ),
            routed_alpha_coverage=bool(
                config.get("routed_alpha_coverage", False)
            ),
            alpha_coverage_threshold=float(
                config.get("alpha_coverage_threshold", 0.5)
            ),
            alpha_coverage_residual_margin=float(
                config.get("alpha_coverage_residual_margin", 0.0)
            ),
        )

    def initialize_robust_selector_from_base(self) -> None:
        """Start the robustness selector as an exact copy of the clean selector."""
        if (
            self.robust_local_palette_projection is None
            or self.robust_rgb_source_edit_logits is None
            or self.robust_rgb_source_choice_logits is None
            or self.local_palette_projection is None
            or self.rgb_source_edit_logits is None
            or self.rgb_source_choice_logits is None
        ):
            raise ValueError("both robust and hierarchical selectors are required")
        self.robust_local_palette_projection.load_state_dict(
            self.local_palette_projection.state_dict()
        )
        self.robust_rgb_source_edit_logits.load_state_dict(
            self.rgb_source_edit_logits.state_dict()
        )
        self.robust_rgb_source_choice_logits.load_state_dict(
            self.rgb_source_choice_logits.state_dict()
        )

    def initialize_robust_structure_from_base(self) -> None:
        """Initialize the direct structure head from the frozen v0.5 RGB head."""
        if self.robust_structure_head is None:
            raise ValueError("robust_structure must be enabled")
        destination = self.robust_structure_head.state_dict()
        source = self.pixel_head.state_dict()
        self.robust_structure_head.load_state_dict(
            {name: source[name] for name in destination}
        )

    def encode_reference(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.pyramid({"d32": self.encoder(reference[:, :3])["d32"]})

    def forward(
        self,
        reference: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        encoded_f32: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        guide_rgb = self._colour_guide(reference)
        guide_alpha, alpha_coverage = self._alpha_guides(reference)
        features = (
            self.encode_reference(reference)["f32"]
            if encoded_f32 is None
            else encoded_f32
        )
        hidden = self.decoder(features + self.position)
        gate_hidden = None
        if self.guide_projection is not None:
            if guide_rgb is None or guide_alpha is None or alpha_coverage is None:
                raise ValueError(
                    "sparse correction requires a four-channel reference and guides"
                )
            guide_features = torch.cat(
                (
                    guide_rgb.float() / 127.5 - 1.0,
                    guide_alpha[:, None].float(),
                    alpha_coverage[:, None],
                    (alpha_coverage - guide_alpha.float()).abs()[:, None],
                ),
                dim=1,
            )
            gate_hidden = hidden + self.guide_projection(guide_features)
        outputs = self.pixel_head(
            hidden,
            target if self.teacher_forcing else None,
            guide_rgb=guide_rgb,
            guide_alpha=guide_alpha,
            gate_hidden=gate_hidden,
            guide_strength=self.guide_strength,
            identity_bias=self.identity_bias,
        )
        if self.noncircular_expert:
            assert self.noncircular_alpha_logits is not None
            assert self.noncircular_alpha_edit_logits is not None
            if gate_hidden is None:
                raise ValueError("noncircular expert requires sparse gate features")
            outputs["noncircular_alpha"] = self.noncircular_alpha_logits(hidden)
            outputs["noncircular_alpha_edit"] = (
                self.noncircular_alpha_edit_logits(gate_hidden)
            )
            outputs["noncircular_route"] = self._noncircular_route(reference)
        if alpha_coverage is not None:
            # Preserve the continuous guide for v0.9.1 decoding and future
            # multi-resolution heads. The public 32px output remains binary.
            outputs["alpha_coverage"] = alpha_coverage
        if self.robust_structure:
            if (
                self.robust_structure_input is None
                or self.robust_structure_spatial is None
                or self.robust_structure_output is None
                or self.robust_structure_head is None
                or guide_alpha is None
                or alpha_coverage is None
            ):
                raise ValueError("robust structure modules require RGBA guides")
            area_rgb = self._resized_colour_guide(reference, "area")
            structure_guides = torch.cat(
                (
                    area_rgb.float() / 127.5 - 1.0,
                    guide_alpha[:, None].float(),
                    alpha_coverage[:, None],
                ),
                dim=1,
            )
            structure_features = self.robust_structure_input(
                torch.cat((hidden, structure_guides), dim=1)
            )
            structure_features = self.robust_structure_spatial(
                structure_features
            )
            structure_hidden = hidden + self.robust_structure_output(
                structure_features
            )
            structure_outputs = self.robust_structure_head(
                structure_hidden,
                None,
                guide_rgb=area_rgb,
                guide_alpha=guide_alpha,
                guide_strength=0.0,
                identity_bias=self.robust_structure_identity_bias,
            )
            for name in ("red", "green", "blue", "alpha"):
                outputs[f"structure_{name}"] = structure_outputs[name]
            if self.noncircular_expert:
                assert self.noncircular_structure_alpha_logits is not None
                outputs["noncircular_structure_alpha"] = (
                    self.noncircular_structure_alpha_logits(structure_hidden)
                )
            outputs["structure_guide_rgb"] = area_rgb
            structure_route = self._structure_route(reference)
            outputs["structure_route"] = structure_route
            structure_rgb = torch.stack(
                [
                    structure_outputs["red"].argmax(dim=1),
                    structure_outputs["green"].argmax(dim=1),
                    structure_outputs["blue"].argmax(dim=1),
                ],
                dim=1,
            )
            outputs["structure_rgb_candidate"] = self._blend_structure_rgb(
                structure_rgb, area_rgb
            )
            if self.continuous_colour_refine:
                if (
                    self.robust_refine_input is None
                    or self.robust_refine_spatial is None
                    or self.robust_refine_delta is None
                    or self.robust_refine_rgb_edit is None
                ):
                    raise ValueError("continuous refinement modules are unavailable")
                refine_guides = torch.cat(
                    (
                        outputs["structure_rgb_candidate"].float() / 127.5 - 1.0,
                        area_rgb.float() / 127.5 - 1.0,
                    ),
                    dim=1,
                )
                refine_features = self.robust_refine_input(
                    torch.cat((structure_features, refine_guides), dim=1)
                )
                refine_features = self.robust_refine_spatial(refine_features)
                refine_delta = (
                    self.robust_refine_delta(refine_features).tanh()
                    * self.refine_max_delta
                )
                refine_float = (
                    outputs["structure_rgb_candidate"].float() + refine_delta
                ).clamp(0, 255)
                outputs["refine_rgb_float"] = refine_float
                outputs["refine_rgb_candidate"] = refine_float.round().long()
                outputs["refine_delta"] = refine_delta
                outputs["refine_rgb_edit"] = self.robust_refine_rgb_edit(
                    refine_features
                )
                outputs["refine_route"] = structure_route
            if self.semantic_region_refine:
                if (
                    self.semantic_refine_input is None
                    or self.semantic_context is None
                    or self.semantic_fusion is None
                    or self.semantic_refine_spatial is None
                    or self.semantic_refine_delta is None
                    or self.semantic_refine_rgb_edit is None
                    or "refine_delta" not in outputs
                    or "refine_rgb_edit" not in outputs
                ):
                    raise ValueError("semantic region refinement modules are unavailable")
                refine_probability = (
                    outputs["refine_rgb_edit"].float().softmax(dim=1)[:, 1]
                )
                refine_edit = (
                    refine_probability >= self.refine_edit_threshold
                ) & structure_route[:, None, None]
                refined_rgb = (
                    outputs["structure_rgb_candidate"].float()
                    + outputs["refine_delta"].float() * self.refine_scale
                ).clamp(0, 255)
                semantic_base_rgb = torch.where(
                    refine_edit[:, None],
                    refined_rgb,
                    outputs["structure_rgb_candidate"].float(),
                )
                semantic_guides = torch.cat(
                    (
                        semantic_base_rgb / 127.5 - 1.0,
                        area_rgb.float() / 127.5 - 1.0,
                    ),
                    dim=1,
                )
                semantic_local = self.semantic_refine_input(
                    torch.cat((structure_features, semantic_guides), dim=1)
                )
                semantic_contexts = []
                for size, context_module in zip(
                    (16, 8, 4), self.semantic_context, strict=True
                ):
                    context = context_module(
                        F.adaptive_avg_pool2d(semantic_local, (size, size))
                    )
                    semantic_contexts.append(
                        F.interpolate(
                            context,
                            size=semantic_local.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                    )
                semantic_features = F.silu(
                    self.semantic_fusion(
                        torch.cat((semantic_local, *semantic_contexts), dim=1)
                    )
                )
                semantic_features = self.semantic_refine_spatial(
                    semantic_features
                )
                semantic_delta = (
                    self.semantic_refine_delta(semantic_features).tanh()
                    * self.semantic_refine_max_delta
                )
                semantic_float = (
                    semantic_base_rgb + semantic_delta
                ).clamp(0, 255)
                outputs["semantic_base_rgb"] = semantic_base_rgb
                outputs["semantic_refine_delta"] = semantic_delta
                outputs["semantic_refine_rgb_edit"] = (
                    self.semantic_refine_rgb_edit(semantic_features)
                )
                outputs["semantic_rgb_float"] = semantic_float
                outputs["semantic_rgb_candidate"] = semantic_float.round().long()
                outputs["semantic_route"] = structure_route
                if self.noncircular_expert:
                    if (
                        self.noncircular_semantic_refine_input is None
                        or self.noncircular_semantic_context is None
                        or self.noncircular_semantic_fusion is None
                        or self.noncircular_semantic_refine_spatial is None
                        or self.noncircular_semantic_refine_delta is None
                        or self.noncircular_semantic_refine_rgb_edit is None
                    ):
                        raise ValueError("noncircular semantic modules are unavailable")
                    expert_local = self.noncircular_semantic_refine_input(
                        torch.cat((structure_features, semantic_guides), dim=1)
                    )
                    expert_contexts = []
                    for size, context_module in zip(
                        (16, 8, 4),
                        self.noncircular_semantic_context,
                        strict=True,
                    ):
                        context = context_module(
                            F.adaptive_avg_pool2d(expert_local, (size, size))
                        )
                        expert_contexts.append(
                            F.interpolate(
                                context,
                                size=expert_local.shape[-2:],
                                mode="bilinear",
                                align_corners=False,
                            )
                        )
                    expert_features = F.silu(
                        self.noncircular_semantic_fusion(
                            torch.cat(
                                (expert_local, *expert_contexts), dim=1
                            )
                        )
                    )
                    expert_features = (
                        self.noncircular_semantic_refine_spatial(
                            expert_features
                        )
                    )
                    expert_delta = (
                        self.noncircular_semantic_refine_delta(
                            expert_features
                        ).tanh()
                        * self.semantic_refine_max_delta
                    )
                    expert_float = (
                        semantic_base_rgb + expert_delta
                    ).clamp(0, 255)
                    outputs["noncircular_semantic_refine_delta"] = expert_delta
                    outputs["noncircular_semantic_refine_rgb_edit"] = (
                        self.noncircular_semantic_refine_rgb_edit(
                            expert_features
                        )
                    )
                    outputs["noncircular_semantic_rgb_float"] = expert_float
                    outputs["noncircular_semantic_rgb_candidate"] = (
                        expert_float.round().long()
                    )
            if self.global_palette_refine:
                if (
                    self.global_palette_query is None
                    or self.global_palette_key is None
                    or self.global_palette_value is None
                    or self.global_refine_input is None
                    or self.global_refine_spatial is None
                    or self.global_refine_delta is None
                    or self.global_refine_rgb_edit is None
                    or "refine_delta" not in outputs
                    or "refine_rgb_edit" not in outputs
                ):
                    raise ValueError("global palette refinement modules are unavailable")
                refine_probability = (
                    outputs["refine_rgb_edit"].float().softmax(dim=1)[:, 1]
                )
                refine_edit = (
                    refine_probability >= self.refine_edit_threshold
                ) & structure_route[:, None, None]
                refined_rgb = (
                    outputs["structure_rgb_candidate"].float()
                    + outputs["refine_delta"].float() * self.refine_scale
                ).clamp(0, 255)
                global_base_rgb = torch.where(
                    refine_edit[:, None],
                    refined_rgb,
                    outputs["structure_rgb_candidate"].float(),
                )
                query = self.global_palette_query(structure_features)
                key = self.global_palette_key(structure_features)
                value = self.global_palette_value(structure_features)
                batch, _palette_channels, height, width = query.shape
                query_tokens = F.normalize(
                    query.flatten(2).transpose(1, 2).float(), dim=-1
                )
                key_tokens = F.normalize(
                    key.flatten(2).transpose(1, 2).float(), dim=-1
                )
                palette_logits = torch.bmm(query_tokens, key_tokens.transpose(1, 2))
                palette_logits = palette_logits / self.global_palette_temperature
                palette_attention = palette_logits.softmax(dim=-1)
                area_tokens = (
                    area_rgb.float().div(127.5).sub(1.0).flatten(2).transpose(1, 2)
                )
                value_tokens = value.flatten(2).transpose(1, 2)
                palette_rgb = torch.bmm(palette_attention, area_tokens)
                global_context = torch.bmm(palette_attention, value_tokens)
                palette_rgb = palette_rgb.transpose(1, 2).reshape(
                    batch, 3, height, width
                )
                global_context = global_context.transpose(1, 2).reshape(
                    batch, -1, height, width
                )
                global_guides = torch.cat(
                    (
                        global_base_rgb.float() / 127.5 - 1.0,
                        area_rgb.float() / 127.5 - 1.0,
                        palette_rgb,
                    ),
                    dim=1,
                )
                global_features = self.global_refine_input(
                    torch.cat(
                        (structure_features, global_context, global_guides),
                        dim=1,
                    )
                )
                global_features = self.global_refine_spatial(global_features)
                global_delta = (
                    self.global_refine_delta(global_features).tanh()
                    * self.global_refine_max_delta
                )
                global_float = (global_base_rgb + global_delta).clamp(0, 255)
                outputs["global_base_rgb"] = global_base_rgb
                outputs["global_palette_logits"] = palette_logits
                outputs["global_palette_rgb_float"] = (
                    (palette_rgb + 1.0) * 127.5
                ).clamp(0, 255)
                outputs["global_refine_delta"] = global_delta
                outputs["global_refine_rgb_edit"] = self.global_refine_rgb_edit(
                    global_features
                )
                outputs["global_rgb_float"] = global_float
                outputs["global_rgb_candidate"] = global_float.round().long()
                outputs["global_route"] = structure_route
            if self.bounded_feature_warp:
                if (
                    self.robust_warp_spatial is None
                    or self.robust_warp_flow is None
                    or self.robust_warp_rgb_edit is None
                ):
                    raise ValueError("bounded warp modules are unavailable")
                warp_features = self.robust_warp_spatial(structure_features)
                flow = (
                    self.robust_warp_flow(warp_features).tanh()
                    * self.warp_max_pixels
                )
                sampling_grid = self._flow_sampling_grid(flow)
                warped_rgb = F.grid_sample(
                    outputs["structure_rgb_candidate"].float(),
                    sampling_grid,
                    mode="nearest",
                    padding_mode="border",
                    align_corners=True,
                ).round().long()
                outputs["warp_rgb_candidate"] = warped_rgb
                outputs["warp_flow"] = flow
                outputs["warp_rgb_edit"] = self.robust_warp_rgb_edit(
                    warp_features
                )
                outputs["warp_route"] = structure_route
        if self.local_palette_selection:
            if (
                gate_hidden is None
                or guide_rgb is None
                or self.local_palette_projection is None
            ):
                raise ValueError("local palette selection requires sparse RGBA guides")
            local_rgb, local_alpha = self._local_palette(reference)
            local_features = torch.cat(
                (
                    local_rgb.float().permute(0, 2, 1, 3, 4).reshape(
                        reference.shape[0], 48, 32, 32
                    )
                    / 127.5
                    - 1.0,
                    local_alpha.float(),
                ),
                dim=1,
            )
            selection_hidden = gate_hidden + self.local_palette_projection(
                local_features
            )
            candidate_rgb = torch.stack(
                [
                    outputs["red"].argmax(dim=1),
                    outputs["green"].argmax(dim=1),
                    outputs["blue"].argmax(dim=1),
                ],
                dim=1,
            )
            base_rgb = self.pixel_head.decode(
                outputs,
                rgb_edit_threshold=self.rgb_edit_threshold,
                alpha_edit_threshold=self.alpha_edit_threshold,
            )[:, :3]
            if self.hierarchical_palette_selection:
                assert self.rgb_source_edit_logits is not None
                assert self.rgb_source_choice_logits is not None
                outputs["rgb_source_edit"] = self.rgb_source_edit_logits(
                    selection_hidden
                )
                outputs["rgb_source_choice"] = self.rgb_source_choice_logits(
                    selection_hidden
                )
            else:
                assert self.rgb_source_logits is not None
                outputs["rgb_source"] = self.rgb_source_logits(selection_hidden)
            outputs["rgb_candidates"] = torch.cat(
                (
                    base_rgb[:, None],
                    candidate_rgb[:, None],
                    local_rgb,
                ),
                dim=1,
            )
            if self.robust_palette_selection:
                assert self.robust_local_palette_projection is not None
                assert self.robust_rgb_source_edit_logits is not None
                assert self.robust_rgb_source_choice_logits is not None
                robust_hidden = gate_hidden + self.robust_local_palette_projection(
                    local_features
                )
                outputs["robust_rgb_source_edit"] = (
                    self.robust_rgb_source_edit_logits(robust_hidden)
                )
                outputs["robust_rgb_source_choice"] = (
                    self.robust_rgb_source_choice_logits(robust_hidden)
                )
                outputs["robust_route"] = self._robust_route(reference)
        return outputs

    def _noncircular_route(self, reference: torch.Tensor) -> torch.Tensor:
        if reference.shape[1] < 4:
            raise ValueError("noncircular routing requires reference alpha")
        alpha = F.interpolate(
            reference[:, 3:4].float(),
            size=(32, 32),
            mode="nearest-exact",
        )[:, 0] >= 0.5
        template = self.noncircular_circle_template.to(alpha.device)
        mismatch = (alpha != template[None]).float().mean(dim=(1, 2))
        route = mismatch > self.noncircular_route_threshold
        if self.noncircular_bbox_threshold <= 0.0:
            return route
        rows = alpha.any(dim=2)
        columns = alpha.any(dim=1)
        y = torch.arange(32, device=alpha.device)
        x = torch.arange(32, device=alpha.device)
        min_y = torch.where(rows, y[None], 32).amin(dim=1)
        max_y = torch.where(rows, y[None], -1).amax(dim=1)
        min_x = torch.where(columns, x[None], 32).amin(dim=1)
        max_x = torch.where(columns, x[None], -1).amax(dim=1)
        height = (max_y - min_y + 1).clamp(min=0).float() / 32.0
        width = (max_x - min_x + 1).clamp(min=0).float() / 32.0
        compact = (height < self.noncircular_bbox_threshold) | (
            width < self.noncircular_bbox_threshold
        )
        return route | compact

    def _robust_route(self, reference: torch.Tensor) -> torch.Tensor:
        """Route references that are not exact 8x replications of a 128px grid."""
        source = F.interpolate(
            reference.float(), size=(128, 128), mode="nearest-exact"
        )
        reconstructed = F.interpolate(
            source,
            size=reference.shape[-2:],
            mode="nearest-exact",
        )
        mismatch = (reference.float() - reconstructed).abs().amax(dim=(1, 2, 3))
        return mismatch > self.robust_grid_tolerance

    def _structure_route(self, reference: torch.Tensor) -> torch.Tensor:
        """Route high-detail references that cannot be represented on a 128px grid."""
        source = F.interpolate(
            reference.float(), size=(128, 128), mode="nearest-exact"
        )
        reconstructed = F.interpolate(
            source,
            size=reference.shape[-2:],
            mode="nearest-exact",
        )
        grid_mae = (
            reference[:, :3].float() - reconstructed[:, :3]
        ).abs().mean(dim=(1, 2, 3))
        smooth = F.avg_pool2d(
            reference[:, :3].float(),
            kernel_size=3,
            stride=1,
            padding=1,
        )
        high_frequency = (
            reference[:, :3].float() - smooth
        ).abs().mean(dim=(1, 2, 3))
        return (
            (grid_mae >= self.structure_grid_mae_threshold)
            & (high_frequency >= self.structure_high_frequency_threshold)
        )

    @staticmethod
    def _flow_sampling_grid(flow: torch.Tensor) -> torch.Tensor:
        """Convert an output-pixel displacement field to a sampling grid."""
        batch, _, height, width = flow.shape
        y = torch.linspace(
            -1.0, 1.0, height, device=flow.device, dtype=flow.dtype
        )
        x = torch.linspace(
            -1.0, 1.0, width, device=flow.device, dtype=flow.dtype
        )
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        base = torch.stack((grid_x, grid_y), dim=-1)[None].expand(
            batch, -1, -1, -1
        )
        normalized = torch.stack(
            (
                flow[:, 0] * (2.0 / max(1, width - 1)),
                flow[:, 1] * (2.0 / max(1, height - 1)),
            ),
            dim=-1,
        )
        return base + normalized

    def _blend_structure_rgb(
        self, prediction: torch.Tensor, guide: torch.Tensor
    ) -> torch.Tensor:
        if self.robust_structure_blend >= 1.0:
            return prediction.long()
        return (
            prediction.float() * self.robust_structure_blend
            + guide.float() * (1.0 - self.robust_structure_blend)
        ).round().long()

    def _colour_guide(self, reference: torch.Tensor) -> torch.Tensor | None:
        if self.guide_method == "none" or (
            self.guide_strength <= 0 and not self.relative_colour
        ):
            return None
        return self._resized_colour_guide(reference, self.guide_method)

    @staticmethod
    def _resized_colour_guide(
        reference: torch.Tensor, method: str
    ) -> torch.Tensor:
        if method == "nearest":
            # ``nearest-exact`` matches Pillow/scikit-image centre-aligned
            # nearest sampling. Legacy ``nearest`` selects block corners and
            # creates a systematic phase error for integer scale factors.
            resized = F.interpolate(
                reference[:, :3], size=(32, 32), mode="nearest-exact"
            )
        elif method == "area":
            resized = F.interpolate(reference[:, :3], size=(32, 32), mode="area")
        else:
            resized = F.interpolate(
                reference[:, :3],
                size=(32, 32),
                mode="bilinear",
                align_corners=False,
            )
        return ((resized + 1.0) * 127.5).round().clamp(0, 255).long()

    def _alpha_guides(
        self, reference: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.reference_alpha:
            return None, None
        if reference.shape[1] < 4:
            raise ValueError("reference_alpha requires a four-channel reference tensor")
        alpha = reference[:, 3:4].float()
        nearest = F.interpolate(alpha, size=(32, 32), mode="nearest-exact")
        coverage = F.interpolate(alpha, size=(32, 32), mode="area")
        return (nearest[:, 0] >= 0.5).long(), coverage[:, 0]

    def _local_palette(
        self, reference: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sixteen source pixels for every 32px output cell."""
        source_rgb = F.interpolate(
            reference[:, :3], size=(128, 128), mode="nearest-exact"
        )
        source_alpha = F.interpolate(
            reference[:, 3:4].float(), size=(128, 128), mode="nearest-exact"
        )
        batch = reference.shape[0]
        rgb = (
            source_rgb.reshape(batch, 3, 32, 4, 32, 4)
            .permute(0, 3, 5, 1, 2, 4)
            .reshape(batch, 16, 3, 32, 32)
        )
        alpha = (
            source_alpha.reshape(batch, 1, 32, 4, 32, 4)
            .permute(0, 3, 5, 1, 2, 4)
            .reshape(batch, 16, 32, 32)
        )
        rgb = ((rgb + 1.0) * 127.5).round().clamp(0, 255).long()
        return rgb, (alpha >= 0.5).long()

    def decode(self, logits: dict[str, torch.Tensor]) -> torch.Tensor:
        if "noncircular_route" in logits:
            logits = dict(logits)
            route = logits["noncircular_route"].bool()
            replacements = {
                "alpha": "noncircular_alpha",
                "alpha_edit": "noncircular_alpha_edit",
                "structure_alpha": "noncircular_structure_alpha",
                "semantic_refine_delta": "noncircular_semantic_refine_delta",
                "semantic_refine_rgb_edit": (
                    "noncircular_semantic_refine_rgb_edit"
                ),
                "semantic_rgb_float": "noncircular_semantic_rgb_float",
                "semantic_rgb_candidate": (
                    "noncircular_semantic_rgb_candidate"
                ),
            }
            for base_name, expert_name in replacements.items():
                if base_name not in logits or expert_name not in logits:
                    continue
                mask = route.reshape(
                    route.shape[0],
                    *([1] * (logits[base_name].ndim - 1)),
                )
                logits[base_name] = torch.where(
                    mask, logits[expert_name], logits[base_name]
                )
        base = self.pixel_head.decode(
            logits,
            rgb_edit_threshold=self.rgb_edit_threshold,
            alpha_edit_threshold=self.alpha_edit_threshold,
            rgb_source_margin=self.rgb_source_margin,
            rgb_source_edit_threshold=self.rgb_source_edit_threshold,
        )
        if "robust_rgb_source_edit" not in logits:
            robust = base
        else:
            source_edit_probability = (
                logits["robust_rgb_source_edit"].float().softmax(dim=1)[:, 1]
            )
            source_edit = (
                source_edit_probability >= self.robust_rgb_source_edit_threshold
            )
            source_index = logits["robust_rgb_source_choice"].argmax(dim=1) + 1
            source_index = torch.where(
                source_edit, source_index, torch.zeros_like(source_index)
            )
            gather_index = source_index[:, None, None].expand(
                -1, 1, 3, -1, -1
            )
            robust_rgb = logits["rgb_candidates"].long().gather(
                1, gather_index
            ).squeeze(1)
            route = logits["robust_route"].bool()
            rgb = torch.where(
                route[:, None, None, None], robust_rgb, base[:, :3]
            )
            robust = torch.cat((rgb, base[:, 3:4]), dim=1)
        if "structure_red" not in logits:
            return self._apply_routed_alpha_coverage(robust, logits)
        assert self.robust_structure_head is not None
        structure = self.robust_structure_head.decode(
            {
                name: logits[f"structure_{name}"]
                for name in ("red", "green", "blue", "alpha")
            }
        )
        if self.robust_structure_blend < 1.0:
            blended_rgb = self._blend_structure_rgb(
                structure[:, :3], logits["structure_guide_rgb"]
            )
            structure = torch.cat((blended_rgb, structure[:, 3:4]), dim=1)
        if "warp_rgb_candidate" in logits:
            warp_rgb = logits["warp_rgb_candidate"].long()
            warp_edit_probability = (
                logits["warp_rgb_edit"].float().softmax(dim=1)[:, 1]
            )
            warp_edit = (
                warp_edit_probability >= self.warp_edit_threshold
            ) & logits["warp_route"].bool()[:, None, None]
            structure_rgb = torch.where(
                warp_edit[:, None], warp_rgb, structure[:, :3]
            )
            structure = torch.cat((structure_rgb, structure[:, 3:4]), dim=1)
        if "refine_rgb_candidate" in logits:
            refine_probability = (
                logits["refine_rgb_edit"].float().softmax(dim=1)[:, 1]
            )
            refine_edit = (
                refine_probability >= self.refine_edit_threshold
            ) & logits["refine_route"].bool()[:, None, None]
            refine_rgb = (
                logits["structure_rgb_candidate"].float()
                + logits["refine_delta"].float() * self.refine_scale
            ).clamp(0, 255).round().long()
            structure_rgb = torch.where(
                refine_edit[:, None],
                refine_rgb,
                structure[:, :3],
            )
            structure = torch.cat((structure_rgb, structure[:, 3:4]), dim=1)
        if "global_rgb_candidate" in logits:
            global_rgb = (
                logits["global_base_rgb"].float()
                + logits["global_refine_delta"].float()
                * self.global_refine_scale
            ).clamp(0, 255).round().long()
            global_route = logits["global_route"].bool()
            global_edit_probability = (
                logits["global_refine_rgb_edit"].float().softmax(dim=1)[:, 1]
            )
            global_edit = (
                global_edit_probability >= self.global_refine_edit_threshold
            ) & global_route[:, None, None]
            structure_rgb = torch.where(
                global_edit[:, None],
                global_rgb,
                structure[:, :3],
            )
            structure = torch.cat((structure_rgb, structure[:, 3:4]), dim=1)
        if "semantic_rgb_candidate" in logits:
            semantic_rgb = (
                logits["semantic_base_rgb"].float()
                + logits["semantic_refine_delta"].float()
                * self.semantic_refine_scale
            ).clamp(0, 255).round().long()
            semantic_route = logits["semantic_route"].bool()
            semantic_edit_probability = (
                logits["semantic_refine_rgb_edit"].float().softmax(dim=1)[:, 1]
            )
            semantic_edit = (
                semantic_edit_probability >= self.semantic_refine_edit_threshold
            ) & semantic_route[:, None, None]
            structure_rgb = torch.where(
                semantic_edit[:, None],
                semantic_rgb,
                structure[:, :3],
            )
            structure = torch.cat((structure_rgb, structure[:, 3:4]), dim=1)
        structure_route = logits["structure_route"].bool()
        output = torch.where(
            structure_route[:, None, None, None],
            structure,
            robust,
        )
        return self._apply_routed_alpha_coverage(output, logits)

    def _apply_routed_alpha_coverage(
        self,
        output: torch.Tensor,
        logits: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Use analytical coverage on the protected non-circular branch.

        Pixels close to the threshold can optionally retain the learned alpha
        result, providing a bounded residual region without changing RGB.
        """
        if (
            not self.routed_alpha_coverage
            or "noncircular_route" not in logits
            or "alpha_coverage" not in logits
        ):
            return output
        route = logits["noncircular_route"].bool()
        coverage = logits["alpha_coverage"].float()
        coverage_alpha = (coverage >= self.alpha_coverage_threshold).long()
        confident = (
            (coverage - self.alpha_coverage_threshold).abs()
            >= self.alpha_coverage_residual_margin
        )
        replace = route[:, None, None] & confident
        alpha = torch.where(replace, coverage_alpha, output[:, 3])
        return torch.cat((output[:, :3], alpha[:, None]), dim=1)

    @torch.inference_mode()
    def predict(self, reference: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        predictions = self.decode(self(reference))
        self.train(was_training)
        return predictions
