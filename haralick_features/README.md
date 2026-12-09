# Haralick Texture Features (GLCM), from scratch

Grey-level co-occurrence matrices and Haralick texture features with
numpy only: contrast, dissimilarity, homogeneity, energy, ASM,
correlation, entropy, max probability, mean and std.

## Why

Histograms cannot tell a checkerboard from random noise with the same
grey levels; the GLCM can, because it records which grey levels occur
*next to* each other at a given distance and angle. Haralick features
(1973) summarise that matrix into a compact texture descriptor still
used in medical imaging, remote sensing and surface inspection.

Input conventions are explicit: `glcm` takes an already-quantised
integer image with values in `[0, levels)`; `quantize_image` and
`compute_features` take float `[0, 1]` or `uint8` `[0, 255]` images
and quantise first. Out-of-range values raise instead of being
silently rescaled.

## Usage

```bash
python haralick_features/demo.py
```

```python
import numpy as np
from haralick_features.haralick import compute_features, glcm, haralick_features, quantize_image

image = np.load("texture_gray.npy")      # float 0-1 or uint8
features = compute_features(image, levels=16)   # averaged over 4 angles
print(features["contrast"], features["homogeneity"], features["energy"])

quantized = quantize_image(image, levels=16)
matrix = glcm(quantized, levels=16, distance=1, angle=0)  # symmetric, normed
print(haralick_features(matrix))
```

Angles are 0/45/90/135 degrees (right, up-right, up, up-left).

## Run tests

```bash
python -m pytest tests/test_haralick_features.py -v
```
