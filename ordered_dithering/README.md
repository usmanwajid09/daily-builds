# Ordered Dithering

Bayer ordered dithering (numpy only) for grayscale and colour images,
with 2x2, 4x4, 8x8 (or 16x16) threshold matrices and a configurable
number of output levels.

## How it works

- `bayer_matrix(size)` — recursive Bayer indices normalised to
  `(index + 0.5) / size**2`, evenly spaced thresholds in (0, 1).
- `ordered_dither(image, matrix_size=4, levels=2)` — each pixel is
  scaled to `levels - 1` steps; the fractional part is compared with
  the tiled Bayer threshold at that position, so local mean intensity
  is preserved while only `levels` intensities per channel remain.
  Accepts grayscale `(H, W)` or colour `(H, W, 3)`, uint8 or float in
  [0, 1], and returns the same kind.

Invalid inputs (bad matrix size, `levels < 2`, wrong shape, float
values outside [0, 1]) raise `ValueError`.

## How to run

```bash
python ordered_dithering/demo.py
python -m pytest tests/test_ordered_dithering.py -q
```

## Example output

```
Bayer 2x2: unique values [0, 255], mean 127.50 -> 127.50
Bayer 4x4: unique values [0, 255], mean 127.50 -> 127.50
Bayer 8x8: unique values [0, 255], mean 127.50 -> 129.49
Colour 4x4 levels=2: unique values per channel [[0, 255], [0, 255], [0, 255]], mean 127.34 -> 127.50
```
