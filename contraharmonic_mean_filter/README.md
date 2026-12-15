# contraharmonic_mean_filter

Contraharmonic mean filter with order Q — removes salt *or* pepper
depending on the sign of Q — from scratch with numpy only.

**Convention:** input is a 2-D grayscale image as floats in `[0, 255]`;
output is a new float64 array of the same shape, input never modified,
replicate (edge) padding at the borders.

## How it works

Each output pixel is `sum(window ** (Q + 1)) / sum(window ** Q)`:

- `Q > 0` weights bright values more → removes **pepper** (black).
- `Q < 0` weights dark values more → removes **salt** (white).
- `Q = 0` is exactly the arithmetic mean; `Q = -1` is exactly the
  harmonic mean.

The wrong sign amplifies the polarity you meant to remove, and no
single Q removes salt and pepper at once (use a median-type filter for
that). With `Q < 0` a window containing a 0 returns exactly `0.0` (the
limiting value); an all-zero window returns `0.0` for every Q. Values
are scaled to `[0, 1]` internally so large |Q| cannot overflow.

## Usage

```python
from contraharmonic_mean_filter.contraharmonic_mean_filter import (
    contraharmonic_mean_filter,
)

no_pepper = contraharmonic_mean_filter(noisy, kernel_size=3, q=1.5)
no_salt = contraharmonic_mean_filter(noisy, kernel_size=3, q=-1.5)
```

Invalid inputs (non-2-D, empty, non-finite, values outside `[0, 255]`,
even or `< 3` `kernel_size`, non-finite `q`) raise `ValueError` with a
message naming the problem.

## Demo

```bash
python contraharmonic_mean_filter/demo.py
```

64×64 synthetic scene; prints MSE/PSNR before/after for 10% pepper
with Q=+1.5 (16.93 dB → 25.01 dB), 10% salt with Q=-1.5
(13.85 dB → 24.87 dB), and the wrong-sign case collapsing to 9.11 dB.

## Tests

```bash
python -m pytest tests/test_contraharmonic_mean_filter.py -q
```
