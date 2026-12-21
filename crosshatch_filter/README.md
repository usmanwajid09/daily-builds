# Crosshatch Filter

Engraving-style crosshatching (numpy only). Four hatch-line families
are layered in as pixel darkness `1 - gray` grows:

| darkness | lines added |
|---|---|
| > 0.2 | diagonal |
| > 0.4 | anti-diagonal (crossing the first) |
| > 0.6 | horizontal |
| > 0.8 | vertical |

Highlights stay blank paper, mid-tones get one or two diagonal
directions, and shadows become a dense four-way mesh. `spacing` is
the distance between lines in a family, `line_width` their thickness.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxW grayscale (ink on paper), mirroring the
input kind.

## Run

```bash
python crosshatch_filter/demo.py
python -m pytest tests/test_crosshatch_filter.py -q
```

## Example

```python
from crosshatch_filter import apply_crosshatch, ink_coverage, make_test_image

image = make_test_image(64, 64)          # gradients + dark disc, float in [0, 1]
hatched = apply_crosshatch(image, spacing=6, line_width=1)
print(ink_coverage(hatched))             # share of pixels that are ink
```

## API

- `apply_crosshatch(image, spacing=6, line_width=1, thresholds=(0.2, 0.4, 0.6, 0.8), ink=0.0, paper=1.0)` → HxW hatched image
- `hatch_masks(shape, spacing=6, line_width=1)` → four boolean line-family masks
- `ink_coverage(hatched, threshold=0.5)` → inked pixel share
- `to_grayscale(image)` → HxW float grayscale in [0, 1]
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
