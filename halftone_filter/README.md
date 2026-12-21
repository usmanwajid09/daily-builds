# Halftone Filter

Classic newspaper halftoning (numpy only). The image is divided into
a grid of square cells (`cell_size` pixels across); each cell gets
one centred circular ink dot whose area fraction equals the cell's
mean darkness:

```
pi * r^2 / cell_size^2 = darkness   =>   r = cell_size * sqrt(darkness / pi)
```

Pixels inside a dot become black, the rest white. The output is
purely binary, yet its local mean tracks the original tone: light
areas get pin-prick dots, shadows get fat dots that nearly merge.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxW grayscale, binary, mirroring the input
kind (0/255 for uint8, 0.0/1.0 for float).

## Run

```bash
python halftone_filter/demo.py
python -m pytest tests/test_halftone_filter.py -q
```

## Example

```python
from halftone_filter import apply_halftone, ink_coverage, make_test_image

image = make_test_image(64, 64)          # gradients + dark disc, float in [0, 1]
dots = apply_halftone(image, cell_size=6)
print(ink_coverage(dots))                # share of pixels that are ink
```

## API

- `apply_halftone(image, cell_size=6)` → HxW binary halftone
- `dot_radius(darkness, cell_size=6)` → ink-dot radius for a darkness
- `cell_darkness(gray, cell_size=6)` → per-cell mean darkness grid
- `ink_coverage(halftone)` → black-pixel share
- `to_grayscale(image)` → HxW float grayscale in [0, 1]
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
