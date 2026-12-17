# xyz_color_converter

sRGB <-> CIE XYZ conversion from scratch (numpy only), D65 white point
`(0.95047, 1.0, 1.08883)`. Images are float arrays of shape `(H, W, 3)`
with sRGB in `[0, 1]`. Conversion gamma-linearises sRGB, applies the
sRGB/D65 matrix, and inverts with gamma compression, clipping
out-of-gamut XYZ back into `[0, 1]`.

## Usage

```python
import numpy as np
from xyz_color_converter import srgb_to_xyz, xyz_to_srgb, srgb_to_linear

image = np.random.default_rng(0).random((64, 64, 3))
xyz = srgb_to_xyz(image)     # CIE XYZ, Y of white = 1
back = xyz_to_srgb(xyz)      # round-trip to ~2e-6
linear = srgb_to_linear(image)
```

Invalid shapes, non-finite values, sRGB outside `[0, 1]`, or negative /
implausibly large XYZ raise `ValueError`.

## Demo

```
cd ~/workspace/daily-builds && ~/workspace/db-venv/bin/python -m xyz_color_converter.demo
```

Prints XYZ for white (the D65 white point), the primaries, mid-grey
and black, then the round-trip max error on a 64x64 random image
(~1.6e-6, limited by the published matrix coefficients).
