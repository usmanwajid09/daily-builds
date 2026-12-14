# Surface Blur Filter

Edge-preserving smoothing in the style of Photoshop's Surface Blur.
Images are float arrays in `[0, 1]`, grayscale `(H, W)` or RGB
`(H, W, 3)`.

## How it works

Each pixel is averaged with neighbours inside `radius`, weighted by a
spatial Gaussian (sigma = radius/2) times a range weight that falls
linearly from 1 at zero value difference to 0 at `threshold`. A
neighbour across a strong edge (difference >= `threshold`) contributes
nothing, so flat surfaces smooth out while edges stay put. For RGB the
difference is the RMS difference across channels. Borders use edge
replication.

## Usage

```python
import numpy as np
from surface_blur_filter.surface_blur_filter import surface_blur

image = np.full((40, 60), 0.2)
image[:, 30:] = 0.8
filtered = surface_blur(image, radius=4, threshold=0.15)
```

A small `threshold` preserves faint edges but smooths less; a large
one approaches a plain Gaussian blur. Helpers: `range_weight`,
`spatial_kernel`, `edge_contrast`.

## Run

```bash
python surface_blur_filter/demo.py
python -m pytest tests/test_surface_blur_filter.py -q
```
