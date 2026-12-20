# Solarize Filter

Partial tone inversion (the Sabatier effect) for RGB images
(numpy only).

Tones above a threshold are flipped, tones below are left alone,
independently per channel:

```
out = v        if v <  threshold
out = 1 - v    if v >= threshold
```

The tone curve is V-shaped with a peak at the threshold: bright skies
go dark, and colours shift where only some channels cross the
threshold. `threshold=0` inverts everything; `threshold=1` inverts
only pure white.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
threshold is always in normalised [0, 1] units, and the output
mirrors the input kind.

## Run

```bash
python solarize_filter/demo.py
python -m pytest tests/test_solarize_filter.py -q
```

## Example

```python
from solarize_filter import apply_solarize, inverted_fraction, make_test_image

image = make_test_image(64, 64)      # gradients + disc, float in [0, 1]
out = apply_solarize(image, threshold=0.5)
print(inverted_fraction(image, 0.5)) # share of values flipped
```

## API

- `apply_solarize(image, threshold=0.5)` → solarized image
- `solarize_curve(values, threshold=0.5)` → tone curve on [0, 1] values
- `inverted_fraction(image, threshold=0.5)` → fraction of values flipped
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
