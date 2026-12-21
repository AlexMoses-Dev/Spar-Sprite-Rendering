"""Canonical RGBA codec.

The training representation is four integer channels:
R/G/B in [0, 255], alpha in {0, 1}. Transparent RGB is always zeroed.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import torch
from PIL import Image


class AlphaPolicy(str, Enum):
    REJECT = "reject"
    THRESHOLD = "threshold"


def canonicalize_rgba(
    image: Image.Image, alpha_policy: AlphaPolicy | str = AlphaPolicy.REJECT
) -> Image.Image:
    """Convert to canonical RGBA and enforce binary alpha."""
    policy = AlphaPolicy(alpha_policy)
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    # Inspect the alpha histogram once to catch any partially visible pixels.
    histogram = alpha.histogram()
    semitransparent = next(
        (value for value, count in enumerate(histogram[1:255], start=1) if count),
        None,
    )
    if semitransparent is not None and policy is AlphaPolicy.REJECT:
        raise ValueError(
            f"semi-transparent alpha value {semitransparent} found; "
            "use alpha_policy='threshold' to canonicalise"
        )
    if semitransparent is not None:
        # The threshold policy snaps partial coverage to a binary silhouette.
        alpha = alpha.point([0] * 128 + [255] * 128)

    # Pillow performs this mask operation in native code. Apart from being much
    # faster than walking four million bytes in Python for a 1024px reference,
    # it guarantees that hidden RGB cannot leak through transparent pixels.
    rgb = Image.new("RGB", rgba.size)
    rgb.paste(rgba.convert("RGB"), mask=alpha)
    canonical = rgb.convert("RGBA")
    canonical.putalpha(alpha)
    return canonical


def load_rgba(
    path: str | Path, alpha_policy: AlphaPolicy | str = AlphaPolicy.REJECT
) -> Image.Image:
    with Image.open(path) as image:
        return canonicalize_rgba(image, alpha_policy)


def rgba_to_target_tensor(image: Image.Image) -> torch.Tensor:
    """Return [4,H,W] long tensor with binary alpha."""
    rgba = canonicalize_rgba(image)
    width, height = rgba.size
    flat = torch.frombuffer(bytearray(rgba.tobytes()), dtype=torch.uint8).long()
    # Pillow stores channels last. The model expects them first.
    tensor = flat.reshape(height, width, 4).permute(2, 0, 1).contiguous()
    tensor[3].floor_divide_(255)
    return tensor


def rgba_to_reference_tensor(
    image: Image.Image, include_alpha: bool = False
) -> torch.Tensor:
    """Return canonical reference channels.

    RGB is represented in [-1,1]. When requested, alpha is appended as a
    fourth channel in [0,1] so transparent black remains distinguishable from
    opaque black.
    """
    rgba = canonicalize_rgba(image)
    width, height = rgba.size
    # Read the packed bytes before switching to channel-first layout.
    flat = torch.frombuffer(bytearray(rgba.tobytes()), dtype=torch.uint8).float()
    tensor = flat.reshape(height, width, 4).permute(2, 0, 1).contiguous()
    # Keep alpha on its own scale so the model can use it as a mask.
    rgb = tensor[:3] / 127.5 - 1.0
    if not include_alpha:
        return rgb
    return torch.cat((rgb, tensor[3:4] / 255.0), dim=0)


def target_tensor_to_rgba(tensor: torch.Tensor) -> Image.Image:
    """Convert [4,H,W] or [H,W,4] integer tensor to a canonical RGBA image."""
    values = tensor.detach().to("cpu")
    if values.ndim != 3:
        raise ValueError(f"expected rank-3 tensor, got shape {tuple(values.shape)}")
    if values.shape[0] == 4:
        # Accept channel-first predictions at the image boundary.
        values = values.permute(1, 2, 0)
    if values.shape[-1] != 4:
        raise ValueError(f"expected four channels, got shape {tuple(values.shape)}")
    # Work on a copy so saving the PNG cannot alter the caller's tensor.
    values = values.long().clone()
    values[..., :3].clamp_(0, 255)
    # Map the model's binary mask to the PNG alpha range.
    values[..., 3] = (values[..., 3] > 0).long() * 255
    values[..., :3] *= (values[..., 3:4] > 0).long()
    # Pillow expects adjacent RGB and alpha bytes for each pixel.
    array = values.to(torch.uint8).contiguous().numpy()
    return Image.fromarray(array, mode="RGBA")


def save_target_tensor(tensor: torch.Tensor, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    target_tensor_to_rgba(tensor).save(output, format="PNG")
