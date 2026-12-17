# ycbcr_converter

RGB <-> YCbCr conversion from scratch (numpy only), BT.601 coefficients,
full range (the JPEG variant): every channel in `[0, 1]`, chroma centred
on 0.5 so greys have `Cb = Cr = 0.5`. Images are float arrays of shape
`(H, W, 3)`.

## Usage

```python
import numpy as np
from ycbcr_converter import rgb_to_ycbcr, ycbcr_to_rgb, luma

image = np.random.default_rng(0).random((64, 64, 3))
ycbcr = rgb_to_ycbcr(image)
back = ycbcr_to_rgb(ycbcr)   # round-trip to ~1e-6
grey = luma(image)           # (H, W) brightness only
```

Invalid shapes, non-finite values, or channels outside `[0, 1]` raise
`ValueError`.

## Demo

```
cd ~/workspace/daily-builds && ~/workspace/db-venv/bin/python -m ycbcr_converter.demo
```

Prints YCbCr for white (1, 0.5, 0.5), the primaries (green has the
highest luma, 0.587), mid-grey and black, then the round-trip max
error on a 64x64 random image (~1e-6, from the rounded coefficients).
