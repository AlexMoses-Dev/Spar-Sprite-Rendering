# SPAR v2.17

SPAR v2.17 renders a single 1024 × 1024 reference as native 32, 64 and 128 px RGBA images. Its release-specific change is a 32 px colour correction guided by the 64 px prediction. The bundled checkpoint contains the trained weights and model configuration.

The planet comparison and quickstart below use the v2.17 checkpoint. The [project overview](https://github.com/AlexMoses-Dev/Spar-Sprite-Rendering) includes a v6.0 gallery and separate 7.x experiments on miniature-guided rendering.

## Before the research series

v2.17 was SPAR’s production renderer before the later research series. It was the default model for generating sprites at 32, 64 and 128 px. The release built on the v2.13 cascade to address a slight tint that appeared in a 32 px output. The corresponding 64 px prediction supplied the colour reference for that correction. Release verification compared v2.17 with the previous renderer before promotion.

## How v2.17 renders an image

1. **Prepare the reference.** The CLI clears the RGB values of transparent pixels, scales RGB to −1 through 1, and passes alpha as a fourth channel.
2. **Run the v2.13 cascade.** The model produces an initial 32 px rendering and uses it when scoring local alternatives at 64 px. A 64 px replacement must pass a learned score threshold and a local palette check. The selected 64 px result then guides the 128 px stage.
3. **Check the 32 px colours.** Each 32 px pixel lines up with a 2 × 2 block in the 64 px result. The correction requires a bright, opaque 32 px pixel with a tint in a narrow range, enough bright neutral pixels in the 64 px block, and sufficient texture in the corresponding input region. When all checks pass, the model keeps the original pixel's mean RGB brightness before rounding and takes the colour offset from the neutral guide pixels. It keeps the original alpha.

The colour check runs after the cascade has produced its outputs. The CLI writes the checked 32 px image and the cascade's 64 and 128 px images from one forward pass. [Inference entry point](render.py) · [Cascade refinement](pixel_renderer/models/discrete_refinement64.py) · [Colour correction](pixel_renderer/models/neutral_chroma_guard32.py)

## What the release evaluation showed

On 174 blind references, the 32 px correction activated on zero images. All 64 and 128 px values matched the v2.13 base. A separate plant example exercised the correction on one pixel, changing RGB (224, 215, 234) to (227, 222, 224). The blind set measures preservation, and the plant example shows when the new rule can take effect.

## One input, three resolutions

<img src="examples/orbit.png" alt="Synthetic reference of a ringed planet and stars" width="160">

The top row uses nearest-neighbour sampling. The bottom row shows SPAR. Columns run from 32 to 64 to 128 px. Each image is enlarged to the same width with nearest-neighbour sampling.

![Nearest-neighbour and SPAR renderings of the planet at three sizes](examples/comparison.png)

At 32 px, SPAR softens the planet’s colour bands and darkens the small stars. At 128 px the ring retains a narrow highlight. This synthetic example illustrates the trade-off between smooth contours and small, high-contrast details.

## Run on CPU

Use Python 3.12 in a virtual environment. If you cloned the GitHub repository, use Git LFS to fetch the bundled checkpoint. Open a terminal in the v2.17 folder, where `render.py` and `requirements.txt` live. [Checkpoint setup](weights/README.md)

```sh
python -m pip install -r requirements.txt
python render.py
```

Open `outputs/spar-32.png`, `outputs/spar-64.png` and `outputs/spar-128.png`. On the Windows test machine, loading the checkpoint, rendering and saving the example took about five seconds after imports using four CPU threads.

To supply your own 1024 × 1024 RGB or RGBA image, use fully opaque or fully transparent pixels. The renderer rejects partial transparency. Choose a new output directory to keep previous renders.

```sh
python render.py reference.png --output my-render
```

Run `python verify.py` to check the checkpoint SHA-256 and reproduce the bundled planet example pixel by pixel. Exact comparisons can be sensitive to the platform and PyTorch build.
