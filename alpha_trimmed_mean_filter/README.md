# alpha_trimmed_mean_filter

Alpha-trimmed mean filter for mixed Gaussian + impulse noise, from
scratch with numpy only.

**Convention:** input is a 2-D grayscale image as floats in `[0, 255]`;
output is a new float64 array of the same shape, input never modified,
replicate (edge) padding at the borders.

## How it works

In each `kernel_size` × `kernel_size` window, discard the `d/2` lowest
and `d/2` highest values and average the rest. Trimming removes
salt/pepper extremes; averaging the remainder still suppresses Gaussian
noise. `d = 0` is the arithmetic mean filter; in a 3×3 window `d = 8`
averages the middle value alone, i.e. exactly the median.

## Usage

```python
from alpha_trimmed_mean_filter.alpha_trimmed_mean_filter import (
    alpha_trimmed_mean_filter,
)

filtered = alpha_trimmed_mean_filter(noisy, kernel_size=5, d=8)
```

Invalid inputs (non-2-D, empty, non-finite, values outside `[0, 255]`,
even or `< 3` `kernel_size`, odd/negative `d`, or `d` not smaller than
the window area) raise `ValueError` with a message naming the problem.

## Demo

```bash
python alpha_trimmed_mean_filter/demo.py
```

64×64 synthetic scene with Gaussian noise (σ=12) plus 10%
salt-and-pepper; prints MSE/PSNR against the clean scene before/after
(14.69 dB → 25.54 dB).

## Tests

```bash
python -m pytest tests/test_alpha_trimmed_mean_filter.py -q
```
