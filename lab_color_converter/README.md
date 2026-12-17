# lab_color_converter

sRGB <-> CIE L*a*b* conversion from scratch (numpy only), via CIE XYZ
with the D65 white point. Images are float arrays of shape `(H, W, 3)`
with sRGB in `[0, 1]`; L* is in `[0, 100]`, a*/b* roughly in
`[-128, 127]`. Includes the CIE76 delta-E colour-difference helper.

## Usage

```python
import numpy as np
from lab_color_converter import srgb_to_lab, lab_to_srgb, delta_e_cie76

image = np.random.default_rng(0).random((64, 64, 3))
lab = srgb_to_lab(image)
back = lab_to_srgb(lab)                 # round-trip to ~2e-6
diff = delta_e_cie76(lab, srgb_to_lab(back))  # (H, W) perceptual distance
```

Invalid shapes, non-finite values, sRGB outside `[0, 1]`, L* outside
`[0, 100]`, or mismatched delta-E shapes raise `ValueError`.

## Demo

```
cd ~/workspace/daily-builds && ~/workspace/db-venv/bin/python -m lab_color_converter.demo
```

Prints L*a*b* for white (100, ~0, ~0), the primaries, mid-grey and
black (0, 0, 0), delta-E for red vs near-red (small) and red vs green
(large), then the round-trip max error on a 64x64 random image (~1.6e-6).
