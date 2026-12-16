# walsh_hadamard_transform

2-D Walsh–Hadamard transform (fast butterfly FWHT), inverse, and
coefficient-truncation reconstruction — from scratch with numpy only.

**Convention:** orthonormal transform. With `H_n` the Sylvester
Hadamard matrix scaled by `1/sqrt(n)`, coefficients are
`H_m @ image @ H_n.T`. Both image dimensions must be powers of two
(rectangles are fine). The transform is its own inverse and preserves
energy exactly (Parseval).

## How it works

The basis functions are ±1 square waves, so the fast transform needs
only additions and subtractions: `fwht_1d` runs the iterative
butterfly in O(n log n), and `wht2` applies it to every row then every
column. For smooth images most energy compacts into a few
low-sequency coefficients, so `truncate_coefficients` (keep the
largest-magnitude fraction, zero the rest) plus `iwht2` gives a
recognisable reconstruction from very few coefficients;
`energy_fraction` measures the compaction and
`reconstruct_with_fraction` does the whole round trip.

## Usage

```python
from walsh_hadamard_transform.walsh_hadamard_transform import (
    wht2, iwht2, reconstruct_with_fraction, energy_fraction)

coeffs = wht2(image)                       # 64x64 -> 64x64 coeffs
assert np.allclose(iwht2(coeffs), image)   # exact inverse
approx = reconstruct_with_fraction(image, keep_fraction=0.05)
print(energy_fraction(coeffs, 0.05))       # share of energy kept
```

Invalid inputs (non-2-D, empty, non-finite, a side that is not a power
of two, `keep_fraction` outside `(0, 1]`, bad matrix order) raise
`ValueError` with a message naming the problem.

## Demo

```bash
python walsh_hadamard_transform/demo.py
```

Smooth 64×64 scene; prints the round-trip error, then energy held and
reconstruction PSNR when keeping 1%, 5%, 10% and 25% of coefficients.

## Tests

```bash
python -m pytest tests/test_walsh_hadamard_transform.py -q
```
