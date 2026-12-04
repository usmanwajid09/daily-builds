# Exposure Fusion

Mertens exposure fusion, implemented from scratch with numpy only —
no OpenCV, no PIL, no scipy. Blends a bracketed set of exposures of
the same scene into one image that keeps detail in the shadows *and*
the highlights, the way HDR merging does without any tone mapping.

## How it works

Each exposure is scored per pixel on three quality measures
(Mertens et al., 2007), then the scores are combined into a weight
map per exposure:

1. **Contrast** — `|Laplacian|` of the grey image. Edges and texture
   score high; flat areas score near zero.
2. **Saturation** — standard deviation across the RGB channels.
   Colourful pixels score high; grey pixels score near zero. A
   grayscale image scores 1 everywhere (no colour information).
3. **Well-exposedness** — a Gaussian around 0.5 (`sigma = 0.2` by
   default). Mid-grey scores ~1; clipped blacks and blown-out whites
   score near 0. For RGB the per-channel Gaussians are multiplied.

The combined weight is `W = C**wc * S**ws * E**we`, normalised per
pixel so the weights sum to 1 across exposures. The fusion itself is
a pyramid blend: weight maps go through Gaussian pyramids, the
exposures through Laplacian pyramids, each band is blended with the
matching weights, and the result is collapsed back to full size.
Blending per frequency band (instead of a hard per-pixel pick) is
what keeps the result seam-free.

All pyramids use a separable 5-tap binomial kernel `[1, 4, 6, 4, 1]/16`
with replicate padding; upsampling inserts zeros and blurs with the
kernel x4. Odd-sized images round-trip exactly (upsampled levels are
cropped or edge-padded to the target shape), so a Laplacian pyramid
reconstructs its input to floating-point error.

## Usage

```python
import numpy as np
from exposure_fusion import exposure_fusion

# Float images in [0, 1]: 2D grayscale or (H, W, 3) RGB.
under = np.clip(scene * 0.35, 0, 1)
normal = scene
over = np.clip(scene * 2.2, 0, 1)

fused = exposure_fusion([under, normal, over])        # (H, W, 3), in [0, 1]
fused = exposure_fusion([under, normal, over], levels=4)

# The pieces are public too:
from exposure_fusion import (
    contrast_weight, saturation_weight, exposure_weight,
    combined_weights, gaussian_pyramid, laplacian_pyramid,
    reconstruct_laplacian_pyramid,
)

weights = combined_weights([under, normal, over])  # sum to 1 per pixel
```

Images must be float arrays with values in `[0, 1]` — a 0-255 image
is rejected with a `ValueError` telling the caller to divide by 255.
At least 2 images are required, all the same shape; inputs must be
finite and non-empty, `levels >= 1`, and the weight exponents
(`wc`, `ws`, `we`) and `sigma` must be positive.

## Run the demo

```bash
PYTHONDONTWRITEBYTECODE=1 python exposure_fusion/demo.py
```

Builds a synthetic 64x96 RGB scene (bright sky gradient, dark
foreground circle, mid-tone checker ground) and three exposures of it
(0.35x, 1.0x, 2.2x), fuses them, and prints numeric proof the fusion
kept detail in both extremes.

Example output:

```
scene: 96x64 RGB, 3 exposures (0.35x, 1.0x, 2.2x)
fused: mean=0.4638 std=0.3717 min=0.0000 max=1.0000
bright region (sky): fused mean=0.2435 vs overexposed mean=1.0000
dark region (circle): fused mean=0.2553 vs underexposed mean=0.0271
mean weight, exposure 0 (factor 0.35x): 0.2458
mean weight, exposure 1 (factor 1.0x): 0.5118
mean weight, exposure 2 (factor 2.2x): 0.2425
```

The sky in the fused image (0.24) is far darker than the blown-out
overexposed shot (1.00), while the dark circle (0.26) is far brighter
than the crushed underexposed shot (0.03) — detail survives at both
ends. The normal exposure carries the most weight overall (0.51), as
expected for a scene that is mostly mid-tones.

## Run the tests

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/test_exposure_fusion.py -q
```

17 tests: identical exposures fuse back to the input, output shape
and `[0, 1]` range (including odd sizes), weights sum to 1, pyramid
reconstruction recovers the input, two-exposure blending lifts the
shadows, the fused image keeps both extremes, invalid inputs raise
`ValueError`, and the fusion is deterministic.
