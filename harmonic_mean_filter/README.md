# harmonic_mean_filter

Harmonic mean filter — a salt-noise specialist — from scratch with
numpy only.

**Convention:** input is a 2-D grayscale image as floats in `[0, 255]`;
output is a new float64 array of the same shape, input never modified,
replicate (edge) padding at the borders.

## How it works

Each output pixel is `kernel_size² / sum(1 / window values)`.
Reciprocals shrink large values, so a bright salt impulse (255) barely
moves the result: salt noise is removed well.

**Zeros / pepper:** one 0 in a window makes the true harmonic mean 0,
so such windows return exactly `0.0` (`1/0` is never evaluated) and
pepper noise blacks out every window it touches. For pepper use
`contraharmonic_mean_filter` with a positive order, or a median filter.

## Usage

```python
from harmonic_mean_filter.harmonic_mean_filter import harmonic_mean_filter

filtered = harmonic_mean_filter(noisy, kernel_size=3)
```

Invalid inputs (non-2-D, empty, non-finite, values outside `[0, 255]`,
even or `< 3` `kernel_size`) raise `ValueError` with a message naming
the problem.

## Demo

```bash
python harmonic_mean_filter/demo.py
```

64×64 synthetic scene with 10% salt noise; prints MSE/PSNR against the
clean scene before/after (13.85 dB → 24.85 dB), plus the same filter on
10% pepper to show the failure mode (9.12 dB).

## Tests

```bash
python -m pytest tests/test_harmonic_mean_filter.py -q
```
