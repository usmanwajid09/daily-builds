# hsv_color_converter

RGB <-> HSV conversion from scratch (numpy only). Images are float
arrays of shape `(H, W, 3)` with RGB in `[0, 1]`; HSV hue is in degrees
`[0, 360]` and saturation/value are in `[0, 1]`. Greys, black and white
get hue 0, saturation 0.

## Usage

```python
import numpy as np
from hsv_color_converter import rgb_to_hsv, hsv_to_rgb, shift_hue

image = np.random.default_rng(0).random((64, 64, 3))
hsv = rgb_to_hsv(image)          # H degrees, S/V in [0, 1]
back = hsv_to_rgb(hsv)           # exact round-trip
rotated = shift_hue(image, 120)  # hue rotation, wrapping at 360
```

Invalid shapes, non-finite values, or out-of-range channels raise
`ValueError` with a message naming the offending quantity.

## Demo

```
cd ~/workspace/daily-builds && ~/workspace/db-venv/bin/python -m hsv_color_converter.demo
```

Prints HSV for red/green/blue/yellow/white/grey/black (red -> H=0,
S=1, V=1; green -> H=120; blue -> H=240), then the round-trip max
error on a 64x64 random image (~1e-16, i.e. exact to float precision),
and red hue-shifted by +120 degrees giving green.
