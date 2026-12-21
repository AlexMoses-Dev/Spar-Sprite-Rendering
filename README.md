# SPAR — neural sprite rendering

> **Source code for later versions coming soon** — This repository currently contains the pre-research version '2.17' which was a production focused version before I switched to using this as a research project. I’m preparing the training and evaluation scripts for release here, along with instructions for reproducing selected experiments.

SPAR renders pixel-art sprites at several resolutions from a single source image. At 32 px, look for the candy stripes, shell highlights and lightning inside the potion bottle.

![Three 1024 px source images beside SPAR outputs at 32, 64 and 128 px](assets/progression.png)

*Selected for visual clarity from SPAR 6.0, Daux, seed 60001 at 8,000 updates. The model predicts each size directly. The sprites are enlarged for comparison. The candy and shell source files were previously upscaled. Artwork by Wenrexa.*

The gallery shows what the multi-output model can produce. In later experiments I tested a different approach, using the smaller sprites to guide the larger render.

## Run the production renderer

[SPAR v2.17](SPAR-v2.17/) was the production renderer before the research series described below. It takes a single 1024 × 1024 reference and renders sprites at 32, 64 and 128 px. Its final colour check uses the 64 px prediction to correct subtle tints in the 32 px output.

The v2.17 folder includes the inference code, trained checkpoint, a CPU quickstart and an example you can reproduce. The gallery below shows results from the later v6.0 research model.

## Does the smaller sprite help?

I tested whether starting with a miniature improved the final image compared with rendering at 128 px directly. The answer depended on which assets I included.

![The miniature reduced error by 7.4% on 167 assets but raised it by 1.1% across the full set of 256](assets/miniatures.svg)

*In experiment 7.4, using a 32 px cue reduced error from 0.08994 to 0.08326 on assets with a supplied miniature. Across the full set, error rose from 0.09061 to 0.09163. That reversal prompted me to test stronger direct baselines.*

## Two examples from the 7.9 comparison

| Asset | Source-only refinement | Miniature-guided refinement | Reference sprite |
| --- | :---: | :---: | :---: |
| Candy | ![Candy, source-only](assets/candy-source-only.png) | ![Candy, guided](assets/candy-miniature-guided.png) | ![Candy, target](assets/candy-target.png) |
| Potion | ![Potion, source-only](assets/potion-source-only.png) | ![Potion, guided](assets/potion-miniature-guided.png) | ![Potion, target](assets/potion-target.png) |

Look at the candy’s diagonal stripes and the highlights on the bottle. With miniature guidance, error fell from **0.10312 to 0.10071** for the candy and rose from **0.03322 to 0.03671** for the potion. I chose these examples to show opposite outcomes. Across the full comparison, source-only refinement had the lower mean error (0.08215 versus 0.08233).

*Reference artwork by Wenrexa, Anime Candy Pack Vol. 5 and Potions Pack Vol. 2. The first two columns show model outputs. The reference artwork is excluded from any code licence.*

## Three ways to produce a sprite

| Approach | What I tested |
| --- | --- |
| Direct | Render at the target resolution in one pass. |
| Progressive | Use a smaller rendering as an intermediate step towards the larger output. |
| Refinement | Start with a direct render and test whether a further correction improves it. |

I trained custom models at 32 × 32, 64 × 64 and 128 × 128 pixels using supplied sprite collections and synthetic controls. One benchmark split used 1,192 parent assets for training, 256 for checkpoint selection and 256 for testing. These counts refer to parent assets, not individual pixels or frames.

## What I found

Smaller intermediate sprites helped on some assets. Across the full cohort, the progressive methods I tested did not consistently outperform direct rendering at 128 × 128.

The best overall result in my 7.x series came from refining the direct render using the source image alone. That finding is specific to the configurations I compared. A few good-looking examples would have given a different impression of the progressive methods.

## How the research evolved

| Experiment | Question and finding |
| --- | --- |
| 7.0–7.1 | I passed pixels and learned features from 32 to 64 to 128 pixels, then added gates to control how much each stage used the earlier rendering. |
| 7.2–7.3 | I tested representing pixels as mixtures of palette colours. Direct raster prediction remained a strong baseline. |
| 7.4 | On the 167 test assets with supplied miniatures, the deterministic chain beat direct raster prediction on every seed. Across all 256 assets, direct rendering had the lowest mean error. |
| 7.5 | On 64 development assets, edits chosen with access to the target reduced error by 13.7% on the renderer used for search, but only 1.2% on a second renderer. The learned editor recovered almost none of that gain. |

The 7.5 comparison used the target to search for helpful edits. It tested how much improvement might be possible, not what a model could achieve on unseen inputs.

## How I evaluated the models

I compared appearance error, silhouette overlap and boundary accuracy on held-out assets. These measures answer different questions. Two images can have a similar overall shape while differing noticeably around the edges.

I built experiment launchers, checkpoint selection and evaluation scripts, live training dashboards and visual comparison reports. Training ran locally on an NVIDIA RTX 3090.

**Tools** — Python, PyTorch, CUDA, NumPy, Pillow, PyYAML, PowerShell, HTML, CSS and JavaScript. I used AI coding assistants during implementation.
