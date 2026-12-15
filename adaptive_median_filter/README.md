# adaptive_median_filter

Adaptive (growing-window) median filter for impulse noise, from
scratch with numpy only.

**Convention:** input is a 2-D grayscale image as floats in `[0, 255]`;
output is a new float64 array of the same shape, input never modified,
replicate (edge) padding at the borders.

## How it works

For each pixel the window starts at `initial_size` (default 3) and
grows by 2 up to `max_size` (default 7), following Gonzalez & Woods:

- **Level A** — if the window median is strictly between the window
  min and max, the median is not an impulse: go to Level B. Otherwise
  grow the window; at `max_size`, output the median.
- **Level B** — if the centre pixel is strictly between the window
  min and max it is clean, so keep it unchanged; otherwise output the
  median.

Growing the window removes dense salt-and-pepper noise that overwhelms
a fixed 3×3 median, while Level B leaves clean pixels (and therefore
detail) untouched.

## Usage

```python
from adaptive_median_filter.adaptive_median_filter import adaptive_median_filter

filtered = adaptive_median_filter(noisy, max_size=7)  # initial_size=3
```

Invalid inputs (non-2-D, empty, non-finite, values outside `[0, 255]`,
even or `< 3` sizes, `initial_size > max_size`) raise `ValueError`
with a message naming the problem.

## Demo

```bash
python adaptive_median_filter/demo.py
```

64×64 synthetic scene with 25% salt-and-pepper noise; prints MSE/PSNR
against the clean scene before/after (11.02 dB → 29.10 dB).

## Tests

```bash
python -m pytest tests/test_adaptive_median_filter.py -q
```
