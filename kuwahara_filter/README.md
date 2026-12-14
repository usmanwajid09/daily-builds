# Kuwahara Filter

Edge-preserving painterly smoothing. Images are float arrays in
`[0, 1]`, grayscale `(H, W)` or RGB `(H, W, 3)`.

## How it works

For each pixel, the `(2*radius + 1)` square window around it is split
into four overlapping `(radius + 1)` quadrants, each containing the
centre pixel. The output is the mean of the quadrant with the lowest
variance (summed over channels for RGB). In flat regions that averages
noise away; near an edge the winning quadrant lies on one side of the
edge, so edges stay sharp and regions flatten into brush-stroke-like
patches. Quadrant sums use integral images, so cost is independent of
radius. Borders use edge replication.

## Usage

```python
import numpy as np
from kuwahara_filter.kuwahara_filter import kuwahara_filter

image = np.full((40, 60), 0.2)
image[:, 30:] = 0.8
filtered = kuwahara_filter(image, radius=2)   # larger radius = broader strokes
```

`quadrant_means_and_variances(image, radius)` exposes the four
quadrant means/variances per pixel, and `flat_region_std(image, mask)`
measures residual noise in a flat region.

## Run

```bash
python kuwahara_filter/demo.py
python -m pytest tests/test_kuwahara_filter.py -q
```
