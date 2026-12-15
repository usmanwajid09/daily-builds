# geometric_mean_filter

Geometric mean filter computed in the log domain, from scratch with
numpy only.

**Convention:** input is a 2-D grayscale image as floats in `[0, 255]`;
output is a new float64 array of the same shape, input never modified,
replicate (edge) padding at the borders.

## How it works

Each output pixel is `(product of window values) ** (1 / kernel_size²)`,
computed as `exp(mean(log(window)))` so large windows never overflow.
It smooths Gaussian noise about as well as the arithmetic mean while
losing less detail.

**Zeros:** one 0 in a window makes the true geometric mean 0, so such
windows return exactly `0.0` (`log(0)` is never evaluated). Pepper
noise therefore blacks out every window it touches — use a median-type
filter for impulse noise.

## Usage

```python
from geometric_mean_filter.geometric_mean_filter import geometric_mean_filter

filtered = geometric_mean_filter(noisy, kernel_size=3)
```

Invalid inputs (non-2-D, empty, non-finite, values outside `[0, 255]`,
even or `< 3` `kernel_size`) raise `ValueError` with a message naming
the problem.

## Demo

```bash
python geometric_mean_filter/demo.py
```

64×64 synthetic scene with Gaussian noise (σ=18); prints MSE/PSNR
against the clean scene before/after (23.05 dB → 25.84 dB).

## Tests

```bash
python -m pytest tests/test_geometric_mean_filter.py -q
```
