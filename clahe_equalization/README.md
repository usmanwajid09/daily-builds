# clahe_equalization

CLAHE (contrast-limited adaptive histogram equalisation) in numpy for
grayscale images in `[0, 1]`: per-tile histograms are clipped at
`clip_limit` × the average bin height (excess redistributed, so
near-uniform tiles don't amplify noise), each tile gets a CDF mapping,
and pixel values bilinearly interpolate between neighbouring tile
mappings so no tile borders show. Global `histogram_equalization`
included for comparison.

## Usage

```python
import numpy as np
from clahe_equalization.clahe_equalization import clahe

img = np.clip(0.4 + 0.1 * np.random.default_rng(0).normal(size=(64, 64)), 0, 1)
enhanced = clahe(img, tile_grid=(8, 8), clip_limit=2.0)  # same shape, [0, 1]
gentle = clahe(img, tile_grid=4, clip_limit=1.5)
```

Non-2-D input, values outside `[0, 1]`, NaN/inf, a tile grid larger
than the image, or a non-positive `clip_limit` raise `ValueError`.

## Demo

```bash
python clahe_equalization/demo.py
```

## Tests

```bash
python -m pytest tests/test_clahe_equalization.py -q
```
