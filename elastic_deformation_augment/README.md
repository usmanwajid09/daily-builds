# Elastic Deformation Augmentation, from scratch

Smooth random warping with numpy only (Simard et al., 2003): per-pixel
random offsets are Gaussian-smoothed (`sigma` = smoothness), scaled by
`alpha` (strength, roughly max displacement in pixels), and the image
is resampled with bilinear interpolation and edge clamping. Works on
HxW and HxWxC images; `alpha=0` is the identity.

## Why

Elastic deformation mimics the wobble of handwriting, tissue, and other
deformable objects, teaching models invariance that flips/rotations
cannot. It was key to early MNIST records and to U-Net's biomedical
segmentation results with tiny labelled sets. Pass the same
`displacement=(dx, dy)` to warp an image and its segmentation mask
identically — a mask warped differently from its image is useless.

## Usage

```bash
python elastic_deformation_augment/demo.py
```

```python
import numpy as np
from elastic_deformation_augment.elastic_deformation_augment import (
    displacement_fields, elastic_deform)

image = np.random.default_rng(0).uniform(0, 1, (64, 64))
mask = (image > 0.5).astype(float)
dx, dy = displacement_fields(image.shape, alpha=6.0, sigma=5.0, seed=0)
warped = elastic_deform(image, displacement=(dx, dy))
warped_mask = elastic_deform(mask, displacement=(dx, dy))
```

## Run tests

```bash
python -m pytest tests/test_elastic_deformation_augment.py -v
```
