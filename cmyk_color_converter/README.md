# cmyk_color_converter

RGB <-> CMYK conversion from scratch (numpy only), the naive subtractive
print transform with key-plate (K) extraction: `K = 1 - max(R, G, B)`,
then `C/M/Y = (1 - channel - K) / (1 - K)`; pure black maps to
`(0, 0, 0, 1)`. RGB images are `(H, W, 3)` in `[0, 1]`, CMYK images are
`(H, W, 4)` in `[0, 1]`. No ICC profile -- exactly invertible.

## Usage

```python
import numpy as np
from cmyk_color_converter import rgb_to_cmyk, cmyk_to_rgb, total_ink_coverage

image = np.random.default_rng(0).random((64, 64, 3))
cmyk = rgb_to_cmyk(image)            # (H, W, 4)
back = cmyk_to_rgb(cmyk)             # exact round-trip
ink = total_ink_coverage(cmyk)       # mean ink per pixel, [0, 4]
```

Invalid shapes (including 3-channel input to `cmyk_to_rgb`),
non-finite values, or channels outside `[0, 1]` raise `ValueError`.

## Demo

```
cd ~/workspace/daily-builds && ~/workspace/db-venv/bin/python -m cmyk_color_converter.demo
```

Prints CMYK for white (0,0,0,0), primaries/secondaries, mid-grey
(0,0,0,0.5 -- all key plate) and black (0,0,0,1), then the round-trip
max error on a 64x64 random image (~1e-16) and mean total ink coverage.
