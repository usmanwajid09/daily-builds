# kaleidoscope_filter

Kaleidoscope / mirror-sector image filter (numpy only). Each pixel's
angle around the image centre is folded into one mirror sector of
`360 / segments` degrees — alternate sectors reflected, like real
kaleidoscope mirrors — and the source pixel at the folded angle and
same radius is copied (nearest neighbour).

## Usage

```python
from kaleidoscope_filter.kaleidoscope_filter import apply_kaleidoscope

out = apply_kaleidoscope(image, segments=8)                 # classic look
out = apply_kaleidoscope(image, segments=12, rotation_degrees=15)
out = apply_kaleidoscope(image, segments=6, center=(40, 30))
```

Accepts HxW grayscale or HxWx3 RGB, float in [0, 1] or uint8; shape and
kind are preserved (grayscale stays grayscale, uint8 in → uint8 out).
Bad shapes, dtypes, out-of-range floats, NaN/inf, segment counts
outside 2–64 and centres outside the image raise `ValueError`.

## Demo

```bash
python kaleidoscope_filter/demo.py
```

## Tests

```bash
python -m pytest tests/test_kaleidoscope_filter.py -q
```
