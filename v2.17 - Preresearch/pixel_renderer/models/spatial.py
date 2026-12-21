"""Shared spatial features for the sprite cascade."""

import torch
from torch import nn
from torch.nn import functional as F


def colour_edges(pixels: torch.Tensor) -> torch.Tensor:
    """Return the strongest RGB change from the left or above, ignoring alpha."""
    rgb = pixels[:, :3].float() / 255.0
    # Compare each pixel with its predecessor along both axes.
    horizontal = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=1)
    vertical = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=1)
    # Pad the missing neighbours so edges line up with their source pixels.
    return torch.maximum(F.pad(horizontal, (1, 0, 0, 0)), F.pad(vertical, (0, 0, 1, 0)))


def residual_branch(
    input_channels: int, hidden_channels: int, dilation: int
) -> nn.Sequential:
    # Match padding to dilation so each branch keeps the same grid size.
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
