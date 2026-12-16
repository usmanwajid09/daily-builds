# midpoint_filter

Midpoint filter — `(max + min) / 2` of each window — from scratch with
numpy only.

**Convention:** input is a 2-D grayscale or HxWx3 colour image as
floats in `[0, 255]`; output is a new float64 array of the same shape,
input never modified. Colour images are filtered channel by channel.

## How it works

Each output pixel is `(max(window) + min(window)) / 2`. Averaging the
two extremes cancels symmetric, randomly distributed noise (Gaussian,
uniform), which is what this order-statistic filter is for. It fails on
impulse noise: one salt or pepper pixel becomes an extreme and drags
the result halfway toward 255 or 0 — use a median filter there.

Borders use `padding`: `"edge"` (replicate, default), `"reflect"`,
`"wrap"`, or `"constant"` (zero padding).

## Usage

```python
from midpoint_filter.midpoint_filter import midpoint_filter

filtered = midpoint_filter(noisy, kernel_size=3, padding="reflect")
```

Invalid inputs (wrong dimensionality, empty, non-finite, values outside
`[0, 255]`, even or `< 3` `kernel_size`, unknown `padding`) raise
`ValueError` with a message naming the problem.

## Demo

```bash
python midpoint_filter/demo.py
```

64×64 synthetic scene with uniform noise in [-40, 40]; prints MSE/PSNR
before/after for 3×3 and 5×5 kernels, plus salt-and-pepper to show the
failure mode.

## Tests

```bash
python -m pytest tests/test_midpoint_filter.py -q
```
