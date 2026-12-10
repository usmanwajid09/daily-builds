# Hu Moments, from scratch

Image moments with numpy only: raw moments, centroid, central and
normalised central moments, the seven Hu invariant moments, their
signed log transform, and a log-Hu distance between two shapes.

## Why

Hu moments describe a shape in seven numbers that barely change when
the shape is translated, scaled, or rotated — a classic feature for
shape matching and OCR. The seventh moment flips sign under
reflection, so it can tell mirror images apart. The log transform
(`-sign(h) * log10(|h|)`) brings the wildly different magnitudes onto
a comparable scale for distances and classifiers.

Input is a 2D, finite, non-negative array with non-zero mass (binary
mask or grayscale). Coordinates: `x` = column, `y` = row.

## Usage

```bash
python hu_moments/demo.py
```

```python
import numpy as np
from hu_moments.hu_moments import centroid, log_hu_moments, hu_distance

mask = np.zeros((60, 60)); mask[10:30, 10:20] = 1.0
print(centroid(mask))          # (x, y) in pixels
print(log_hu_moments(mask))    # 7-vector
print(hu_distance(mask, mask)) # 0.0
```

## Run tests

```bash
python -m pytest tests/test_hu_moments.py -v
```
