"""Trainable anti-aliased reference detail encoder."""

# Blurring before downsampling helps retain stable edge features.

from __future__ import annotations

import itertools
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 32) -> int:
    # GroupNorm needs the channel count to divide evenly into groups.
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        # Project the skip connection only when the channel width changes.
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.norm1(self.conv1(inputs)))
        hidden = self.norm2(self.conv2(hidden))
        return F.silu(hidden + self.skip(inputs))


class BlurPool2d(nn.Module):
    """Fixed [1,2,1]x[1,2,1] low-pass filter followed by stride two."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # Build the blur from two copies of a one-dimensional filter.
        kernel_1d = torch.tensor([1.0, 2.0, 1.0])
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d /= kernel_2d.sum()
        self.register_buffer("kernel", kernel_2d[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Filter each channel independently as the grid shrinks.
        return F.conv2d(inputs, self.kernel, stride=2, padding=1, groups=self.channels)


class Downsample(nn.Module):
    def __init__(self, channels: int, method: str) -> None:
        super().__init__()
        if method == "blurpool":
            self.operation: nn.Module = BlurPool2d(channels)
        elif method == "stride":
            self.operation = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            raise ValueError("downsample must be 'blurpool' or 'stride'")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.operation(inputs)


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, downsample: str) -> None:
        super().__init__()
        self.residual = ResidualBlock(in_channels, out_channels)
        self.downsample = Downsample(out_channels, downsample)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Extract detail before reducing the spatial resolution.
        return self.downsample(self.residual(inputs))


class EncoderStem(nn.Module):
    """Downsample RGB before channel expansion to keep 1024px memory practical."""

    def __init__(
        self, out_channels: int, downsample: str, input_channels: int = 3
    ) -> None:
        super().__init__()
        self.downsample = Downsample(input_channels, downsample)
        self.residual = ResidualBlock(input_channels, out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.residual(self.downsample(inputs))


class DetailEncoder(nn.Module):
    """Produce D128/D64/D32 features.

    At the specified 1024px reference size, the five stages map exactly to
    512/256/128/64/32. Adaptive pooling keeps small smoke-test inputs usable
    without changing the production data contract.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 96, 160, 256),
        downsample: str = "blurpool",
        input_channels: int = 3,
    ) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError("encoder_channels must contain five values")
        self.stem = EncoderStem(channels[0], downsample, input_channels)
        self.stages = nn.ModuleList(
            EncoderStage(source, target, downsample)
            for source, target in itertools.pairwise(channels)
        )
        # Record the channel widths expected by the downstream projections.
        self.output_channels = {
            "p2": channels[0],
            "p4": channels[1],
            "p8": channels[2],
            "p16": channels[3],
            "p32": channels[4],
            "d128": channels[2],
            "d64": channels[3],
            "d32": channels[4],
        }

    def forward(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.stem(reference)
        outputs: dict[str, torch.Tensor] = {"p2": hidden}
        # Save intermediate scales so later stages can reuse fine detail.
        for index, stage in enumerate(self.stages, start=1):
            hidden = stage(hidden)
            outputs[f"p{2 ** (index + 1)}"] = hidden
            if index == 2:
                outputs["d128"] = self._ensure_grid(hidden, 128)
            elif index == 3:
                outputs["d64"] = self._ensure_grid(hidden, 64)
            elif index == 4:
                outputs["d32"] = self._ensure_grid(hidden, 32)
        return outputs

    @staticmethod
    def _ensure_grid(features: torch.Tensor, size: int) -> torch.Tensor:
        # Skip resizing when the requested grid is already available.
        if features.shape[-2:] == (size, size):
            return features
        if features.shape[-2] >= size and features.shape[-1] >= size:
            return F.adaptive_avg_pool2d(features, (size, size))
        return F.interpolate(features, size=(size, size), mode="bilinear", align_corners=False)
