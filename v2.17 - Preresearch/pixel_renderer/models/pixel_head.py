"""Factorised categorical R -> G -> B pixel output head."""

# Green depends on red, and blue depends on both earlier channel choices.

from __future__ import annotations

import torch
from torch import nn


class FactorizedPixelHead(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        embedding_dim: int = 64,
        relative_colour: bool = False,
        sparse_correction: bool = False,
        edit_gate_hidden_channels: int = 0,
    ) -> None:
        super().__init__()
        # Signed byte differences run from -255 through 255, giving 511 classes.
        colour_classes = 511 if relative_colour else 256
        self.red_logits = nn.Conv2d(hidden_channels, colour_classes, 1)
        self.green_logits = nn.Conv2d(hidden_channels, colour_classes, 1)
        self.blue_logits = nn.Conv2d(hidden_channels, colour_classes, 1)
        self.alpha_logits = nn.Conv2d(hidden_channels, 2, 1)
        # Embed the earlier channel choices before predicting the next one.
        self.red_embedding = nn.Embedding(256, embedding_dim)
        self.green_embedding = nn.Embedding(256, embedding_dim)
        self.red_project = nn.Linear(embedding_dim, hidden_channels)
        self.green_project = nn.Linear(embedding_dim, hidden_channels)
        self.relative_colour = relative_colour
        self.sparse_correction = sparse_correction
        if sparse_correction:
            if edit_gate_hidden_channels > 0:
                # The colour and silhouette gates can approve different sets of edits.
                self.rgb_edit_logits = nn.Sequential(
                    nn.Conv2d(
                        hidden_channels,
                        edit_gate_hidden_channels,
                        3,
                        padding=1,
                    ),
                    nn.SiLU(),
                    nn.Conv2d(edit_gate_hidden_channels, 2, 1),
                )
            else:
                self.rgb_edit_logits = nn.Conv2d(hidden_channels, 2, 1)
            self.alpha_edit_logits = nn.Conv2d(hidden_channels, 2, 1)
            rgb_output = (
                self.rgb_edit_logits[-1]
                if isinstance(self.rgb_edit_logits, nn.Sequential)
                else self.rgb_edit_logits
            )
            self._initialize_keep_gate(rgb_output)
            self._initialize_keep_gate(self.alpha_edit_logits)

    @staticmethod
    def _initialize_keep_gate(layer: nn.Conv2d) -> None:
        """Start sparse correction as an exact identity renderer."""
        nn.init.zeros_(layer.weight)
        with torch.no_grad():
            layer.bias.copy_(torch.tensor([2.0, -2.0]))

    @staticmethod
    def _project(
        embedding: nn.Embedding, projection: nn.Linear, values: torch.Tensor
    ) -> torch.Tensor:
        # Reuse the selected channel value as spatial context.
        conditioning = projection(embedding(values.long()))
        return conditioning.permute(0, 3, 1, 2).contiguous()

    def forward(
        self,
        hidden: torch.Tensor,
        target: torch.Tensor | None = None,
        guide_rgb: torch.Tensor | None = None,
        guide_alpha: torch.Tensor | None = None,
        gate_hidden: torch.Tensor | None = None,
        guide_strength: float = 0.0,
        identity_bias: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        # Red is the first channel, so it only needs the decoder features.
        red = self._apply_guide(
            self._apply_identity_bias(
                self._to_absolute_logits(
                    self.red_logits(hidden),
                    None if guide_rgb is None else guide_rgb[:, 0],
                ),
                None if guide_rgb is None else guide_rgb[:, 0],
                identity_bias,
            ),
            None if guide_rgb is None else guide_rgb[:, 0],
            guide_strength,
        )
        # Use the supplied channel during teacher forcing and the prediction otherwise.
        red_values = target[:, 0] if target is not None else red.argmax(dim=1)
        # Condition green on the red value chosen for this pixel.
        hidden_green = hidden + self._project(
            self.red_embedding, self.red_project, red_values
        )
        green = self._apply_guide(
            self._apply_identity_bias(
                self._to_absolute_logits(
                    self.green_logits(hidden_green),
                    None if guide_rgb is None else guide_rgb[:, 1],
                ),
                None if guide_rgb is None else guide_rgb[:, 1],
                identity_bias,
            ),
            None if guide_rgb is None else guide_rgb[:, 1],
            guide_strength,
        )
        green_values = target[:, 1] if target is not None else green.argmax(dim=1)
        # Blue can use both earlier colour choices.
        hidden_blue = hidden_green + self._project(
            self.green_embedding, self.green_project, green_values
        )
        outputs = {
            "red": red,
            "green": green,
            "blue": self._apply_guide(
                self._apply_identity_bias(
                    self._to_absolute_logits(
                        self.blue_logits(hidden_blue),
                        None if guide_rgb is None else guide_rgb[:, 2],
                    ),
                    None if guide_rgb is None else guide_rgb[:, 2],
                    identity_bias,
                ),
                None if guide_rgb is None else guide_rgb[:, 2],
                guide_strength,
            ),
            "alpha": self.alpha_logits(hidden),
        }
        if self.sparse_correction:
            if guide_rgb is None or guide_alpha is None:
                raise ValueError("sparse correction requires RGB and alpha guides")
            # Share the guide features between the colour and alpha gates.
            gate_features = hidden if gate_hidden is None else gate_hidden
            outputs.update(
                {
                    "rgb_edit": self.rgb_edit_logits(gate_features),
                    "alpha_edit": self.alpha_edit_logits(gate_features),
                    "guide_rgb": guide_rgb,
                    "guide_alpha": guide_alpha,
                }
            )
        return outputs

    @staticmethod
    def _apply_guide(
        logits: torch.Tensor,
        guide: torch.Tensor | None,
        strength: float,
    ) -> torch.Tensor:
        """Bias categorical colours toward a reference-derived starting value."""
        if guide is None or strength <= 0:
            return logits
        values = torch.arange(
            256, device=logits.device, dtype=logits.dtype
        ).reshape(1, 256, 1, 1)
        # Colours farther from the guide receive a larger distance penalty.
        distance = (values - guide[:, None].to(logits.dtype)).abs()
        return logits - strength * distance

    @staticmethod
    def _apply_identity_bias(
        logits: torch.Tensor,
        guide: torch.Tensor | None,
        bias: float,
    ) -> torch.Tensor:
        """Add a skip-like prior to the exact reference-derived colour."""
        if guide is None or bias <= 0:
            return logits
        # Bias the colour already present in the guide.
        indices = guide[:, None].long()
        values = torch.full_like(indices, bias, dtype=logits.dtype)
        return logits.scatter_add(1, indices, values)

    def _to_absolute_logits(
        self,
        logits: torch.Tensor,
        guide: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.relative_colour:
            return logits
        if guide is None:
            raise ValueError("relative colour prediction requires an RGB guide")
        # Enumerate output bytes before looking up their relative scores.
        absolute = torch.arange(256, device=logits.device).reshape(1, 256, 1, 1)
        # Translate absolute colours into offsets from the guide for lookup.
        residual_indices = absolute - guide[:, None] + 255
        residual_indices = residual_indices.expand(-1, -1, *guide.shape[-2:])
        return logits.gather(1, residual_indices)

    @staticmethod
    def decode(
        logits: dict[str, torch.Tensor],
        rgb_edit_threshold: float = 0.5,
        alpha_edit_threshold: float = 0.5,
        rgb_source_margin: float = 0.0,
        rgb_source_edit_threshold: float = 0.5,
    ) -> torch.Tensor:
        # Decode all three channel distributions on the same pixel grid.
        candidate_rgb = torch.stack(
            [
                logits["red"].argmax(dim=1),
                logits["green"].argmax(dim=1),
                logits["blue"].argmax(dim=1),
            ],
            dim=1,
        )
        candidate_alpha = logits["alpha"].argmax(dim=1)
        if "rgb_source_edit" in logits:
            # First decide whether a replacement is warranted at this pixel.
            source_edit_probability = (
                logits["rgb_source_edit"].float().softmax(dim=1)[:, 1]
            )
            source_edit = source_edit_probability >= rgb_source_edit_threshold
            source_index = logits["rgb_source_choice"].argmax(dim=1) + 1
            # Rejected edits keep the decoded base colour in slot zero.
            source_index = torch.where(
                source_edit, source_index, torch.zeros_like(source_index)
            )
            # Broadcast the source choice across the three colour channels.
            gather_index = source_index[:, None, None].expand(
                -1, 1, 3, -1, -1
            )
            rgb = logits["rgb_candidates"].long().gather(
                1, gather_index
            ).squeeze(1)
        elif "rgb_source" in logits:
            source_logits = logits["rgb_source"].float()
            # Compare the best alternative with the base score.
            non_guide_score, non_guide_index = source_logits[:, 1:].max(dim=1)
            source_index = non_guide_index + 1
            # The winning alternative must clear the configured margin.
            source_index = torch.where(
                non_guide_score - source_logits[:, 0] >= rgb_source_margin,
                source_index,
                torch.zeros_like(source_index),
            )
            gather_index = source_index[:, None, None].expand(
                -1, 1, 3, -1, -1
            )
            rgb = logits["rgb_candidates"].long().gather(
                1, gather_index
            ).squeeze(1)
        elif "rgb_edit" in logits:
            # With no palette router, the gate chooses between prediction and guide.
            rgb_edit_probability = logits["rgb_edit"].float().softmax(dim=1)[:, 1]
            rgb_edit = rgb_edit_probability >= rgb_edit_threshold
            rgb = torch.where(
                rgb_edit[:, None],
                candidate_rgb,
                logits["guide_rgb"].long(),
            )
        else:
            return torch.cat((candidate_rgb, candidate_alpha[:, None]), dim=1)

        # Alpha has its own confidence threshold.
        alpha_edit_probability = logits["alpha_edit"].float().softmax(dim=1)[:, 1]
        alpha_edit = alpha_edit_probability >= alpha_edit_threshold
        # Keep the current silhouette wherever the alpha edit was rejected.
        alpha = torch.where(
            alpha_edit,
            candidate_alpha,
            logits["guide_alpha"].long(),
        )
        return torch.cat((rgb, alpha[:, None]), dim=1)
