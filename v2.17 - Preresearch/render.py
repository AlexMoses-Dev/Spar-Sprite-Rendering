"""Render one 1024 × 1024 reference at all three SPAR output sizes."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from pixel_renderer.data.codec import (
    load_rgba,
    rgba_to_reference_tensor,
    save_target_tensor,
)
from pixel_renderer.models.neutral_chroma_guard32 import NeutralChromaGuardRenderer128

# Resolve bundled assets relative to this script, even when launched elsewhere.
ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, nargs="?", default=ROOT / "examples/orbit.png"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    if args.device == "cpu":
        # Cap CPU parallelism for the small convolutions in this model.
        torch.set_num_threads(min(4, torch.get_num_threads()))

    # Include checkpoint loading and PNG writes in the reported time.
    start = perf_counter()
    reference = load_rgba(args.input)
    if reference.size != (1024, 1024):
        parser.error("Expected a 1024 × 1024 reference.")
    # The checkpoint supplies both the model layout and its trained weights.
    package = torch.load(
        ROOT / "weights/spar-v2.17.pt", map_location="cpu", weights_only=True
    )
    model = NeutralChromaGuardRenderer128.from_config(package["config"])
    # Fail early if the weights and model layout disagree.
    model.load_state_dict(package["model"], strict=True)
    model.to(args.device).eval()

    # Run the full cascade once. The 32 px colour check uses the 64 px result.
    tensor = rgba_to_reference_tensor(reference, include_alpha=True)
    outputs = model(tensor.unsqueeze(0).to(args.device), cascade_resolution=128)
    args.output.mkdir(parents=True, exist_ok=True)
    # The 128 px output still uses the key from the v2.13 cascade.
    for size, key in [
        (32, "selected32"),
        (64, "selected64"),
        (128, "selected128_pixels_v213"),
    ]:
        save_target_tensor(outputs[key][0], args.output / f"spar-{size}.png")
    print(
        f"Wrote three PNGs to {args.output} in {perf_counter() - start:.2f}s ({args.device})"
    )


if __name__ == "__main__":
    main()
