# fisheye_filter

Fisheye / barrel radial distortion of a float image array in
`[0, 1]` (`H x W` greyscale or `H x W x C`, `C` in {1, 3, 4}), using
numpy with bilinear sampling so edges stay smooth. Each output pixel
at normalised radius `r` (1 = farthest corner) samples the source at
`r * (1 + strength * r**2) / (1 + strength)`: positive `strength`
magnifies the centre and compresses the edges (fisheye/barrel), `0`
is the identity, and negative values give pincushion distortion.
The centre pixel is unchanged, shape is preserved, and the input is
never modified.

## Usage

```python
import numpy as np
from fisheye_filter.fisheye_filter import (
    fisheye_filter, barrel_distort, pincushion_distort)

img = np.random.default_rng(0).random((128, 128, 3))
warped = fisheye_filter(img, strength=1.2)          # strong fisheye
warped = barrel_distort(img, strength=0.4)          # gentle barrel
warped = pincushion_distort(img, strength=0.5)      # opposite effect
warped = fisheye_filter(img, 1.0, center=(40, 90))  # off-centre (x, y)
```

Values outside `[0, 1]`, NaN/inf pixels, bad shapes/channel counts,
`strength <= -1` or `> 5`, an out-of-frame `center`, and a `fill`
outside `[0, 1]` all raise `ValueError`. Scale uint8 images by 255
first.

## Demo

```bash
python fisheye_filter/demo.py
```

## Tests

```bash
python -m pytest tests/test_fisheye_filter.py -q
```
