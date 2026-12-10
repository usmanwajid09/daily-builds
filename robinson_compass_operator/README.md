# Robinson Compass Operator, from scratch

Eight compass masks (45 degrees apart) with numpy only: all responses,
plus magnitude and direction maps from the winning mask at each pixel.

## Why

Compass operators answer two questions at once — how strong is the
edge, and which way does intensity increase — by trying a rotated
gradient mask in every direction and keeping the best. The Robinson
masks are rotations of the Sobel-like east mask, including the four
diagonal directions Sobel alone does not name.

Directions are clockwise in image coordinates: 0 = east (right),
45 = south-east, 90 = south (down), ..., 315 = north-east. Masks are
applied by correlation with replicate padding.

## Usage

```bash
python robinson_compass_operator/demo.py
```

```python
import numpy as np
from robinson_compass_operator.robinson import edge_maps

image = np.zeros((60, 80)); image[15:45, 25:60] = 1.0
magnitude, direction = edge_maps(image)
print(magnitude.max(), direction[30, 25])  # left edge points east: 0
```

## Run tests

```bash
python -m pytest tests/test_robinson_compass_operator.py -v
```
