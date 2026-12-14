# Joint Upscaling Filter

Joint bilateral upsampling (Kopf et al., 2007): upsample a
low-resolution map (e.g. depth) guided by a high-resolution image
(e.g. the matching colour photo). All images are float arrays in
`[0, 1]`; low-res is `(h, w)` or `(h, w, 3)`, the guide is `(H, W)` or
`(H, W, 3)` with `H = factor * h`, `W = factor * w` for an integer
`factor`, and the output matches the low-res channel count.

## How it works

Each output pixel is a weighted average of nearby low-resolution
pixels. Weights combine spatial closeness (`sigma_space`, in low-res
pixels) with guide similarity (`sigma_range`, in `[0, 1]` units): a
low-resolution pixel whose guide value differs from the output pixel's
guide value contributes little. Edges present in the guide therefore
appear sharp in the output even though the low-resolution input never
contained them, and edges can land between low-res block boundaries.

## Usage

```python
import numpy as np
from joint_upscaling_filter.joint_upscaling_filter import (
    joint_bilateral_upsample, nearest_neighbour_upsample)

low_res = np.random.default_rng(0).random((16, 16))   # coarse depth
guide = np.random.default_rng(1).random((64, 64))     # high-res photo
upsampled = joint_bilateral_upsample(low_res, guide, factor=4,
                                     sigma_range=0.05)
```

Helpers: `nearest_neighbour_upsample` (unguided baseline),
`mean_squared_error`.

## Run

```bash
python joint_upscaling_filter/demo.py
python -m pytest tests/test_joint_upscaling_filter.py -q
```
