# max_filter

Maximum filter — brightest pixel in each window, i.e. grayscale
dilation with a flat structuring element — from scratch with numpy
only.

**Convention:** input is a 2-D grayscale or HxWx3 colour image as
floats in `[0, 255]`; output is a new float64 array of the same shape,
input never modified. Colour images are filtered channel by channel.

## How it works

Each output pixel is `max(window)`. Bright regions grow by
`kernel_size // 2` pixels in every direction and dark regions shrink,
so pepper (dark impulse) noise is removed — a lone 0 never survives
brighter neighbours. Salt noise is the failure mode: a lone 255
spreads to a full `kernel_size × kernel_size` block. Use `min_filter`
for salt.

Borders use `padding`: `"edge"` (replicate, default), `"reflect"`,
`"wrap"`, or `"constant"` (zero padding, which never wins a maximum).

## Usage

```python
from max_filter.max_filter import max_filter

filtered = max_filter(noisy, kernel_size=3)
```

Invalid inputs (wrong dimensionality, empty, non-finite, values outside
`[0, 255]`, even or `< 3` `kernel_size`, unknown `padding`) raise
`ValueError` with a message naming the problem.

## Demo

```bash
python max_filter/demo.py
```

64×64 synthetic scene with 10% pepper noise; prints MSE/PSNR
before/after, the salt failure mode, and a colour HxWx3 check.

## Tests

```bash
python -m pytest tests/test_max_filter.py -q
```
