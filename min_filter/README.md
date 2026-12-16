# min_filter

Minimum filter — darkest pixel in each window, i.e. grayscale erosion
with a flat structuring element — from scratch with numpy only.

**Convention:** input is a 2-D grayscale or HxWx3 colour image as
floats in `[0, 255]`; output is a new float64 array of the same shape,
input never modified. Colour images are filtered channel by channel.

## How it works

Each output pixel is `min(window)`. Dark regions grow by
`kernel_size // 2` pixels in every direction and bright regions
shrink, so salt (bright impulse) noise is removed — a lone 255 never
survives darker neighbours. Pepper noise is the failure mode: a lone 0
spreads to a full `kernel_size × kernel_size` block. Use `max_filter`
for pepper.

Borders use `padding`: `"edge"` (replicate, default), `"reflect"`,
`"wrap"`, or `"constant"` (zero padding — blackens border windows,
since 0 always wins a minimum).

## Usage

```python
from min_filter.min_filter import min_filter

filtered = min_filter(noisy, kernel_size=3)
```

Invalid inputs (wrong dimensionality, empty, non-finite, values outside
`[0, 255]`, even or `< 3` `kernel_size`, unknown `padding`) raise
`ValueError` with a message naming the problem.

## Demo

```bash
python min_filter/demo.py
```

64×64 synthetic scene with 10% salt noise; prints MSE/PSNR
before/after, the pepper failure mode, and a colour HxWx3 check.

## Tests

```bash
python -m pytest tests/test_min_filter.py -q
```
