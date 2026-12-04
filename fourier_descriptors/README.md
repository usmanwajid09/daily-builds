# Fourier Descriptors

Shape description via Fourier descriptors, implemented from scratch
with numpy only — no OpenCV, no PIL, no scipy.

## The idea

A closed contour is a list of `(x, y)` points around a shape. Read
each point as a complex number `z = x + i*y` and the contour becomes a
1D complex signal. Its discrete Fourier transform (`np.fft.fft`) gives
the **Fourier descriptors**:

- `F[0]` (DC) is `N` times the centroid — where the shape sits.
- `F[1]` carries the overall size and orientation.
- Higher indices carry progressively finer detail: a circle is fully
  described by `F[1]` alone, while a square's corners live in the
  high frequencies.

That gives three useful operations:

1. **Truncation = smoothing / compression.** Keep only the DC term
   and the lowest frequencies (symmetrically, positive and negative)
   and invert the transform: the shape comes back smoothed, with the
   fine detail — and the noise — removed. A circle reconstructed from
   5 descriptors is essentially exact; a square from 5 descriptors
   has its corners rounded off.
2. **Normalisation = invariance.** Zero the DC term (translation),
   divide by `|F1|` (scale), and rotate every `F[k]` by
   `-k * arg(F1)` (rotation and start point). The normalised
   descriptors of a shape and of a translated, scaled, rotated copy
   are identical.
3. **Matching.** The Euclidean distance between the magnitudes of two
   normalised, truncated descriptor sets is a shape-similarity score:
   small for similar shapes, large for different ones. Contours of
   different lengths are first resampled to a common length by
   arc-length interpolation.

## Usage

```python
import numpy as np
from fourier_descriptors import (
    fourier_descriptors,
    truncate_descriptors,
    reconstruct_shape,
    normalise_descriptors,
    descriptor_distance,
    match_shape,
)

contour = np.array([[10, 0], [0, 10], [-10, 0], [0, -10]], dtype=float)
# ... (in practice, 128 points sampled around the shape)

desc = fourier_descriptors(contour)          # np.fft.fft of x + 1j*y
small = truncate_descriptors(desc, 5)         # keep DC + lowest frequencies
smooth = reconstruct_shape(small)             # (N, 2) array, corners rounded off
norm = normalise_descriptors(desc)            # translation/scale/rotation invariant

d = descriptor_distance(desc_a, desc_b)       # Euclidean distance of magnitudes
best, distances = match_shape(query, [circle, square, triangle])
```

`contour_to_complex` converts an `(N, 2)` contour to the complex
sequence; `resample_contour(contour, n_points)` resamples a closed
contour to `n_points` evenly spaced points by arc-length
interpolation, so contours of different lengths can be compared.
`reconstruct_shape(descriptors, n_points=64)` rebuilds the shape with
a different point count by resampling the spectrum.

Validation raises `ValueError` with a message saying what was wrong:
contours must be `(N, 2)` with `N >= 4` and finite coordinates;
`n_keep` must be an integer between 1 and `N`; `match_shape` needs a
non-empty candidate list and `n_keep >= 2` (scale normalisation needs
`F1`); compared descriptor sets must have the same length (truncate to
a common `n_keep` first). Normalisation raises `ValueError` if
`|F1| == 0` — a degenerate contour with no first harmonic.

## Run the demo

```bash
PYTHONDONTWRITEBYTECODE=1 python fourier_descriptors/demo.py
```

Builds four 128-point contours (circle, ellipse with semi-axes 10 and
8, square, triangle), reconstructs the circle from 5 descriptors,
prints descriptor distances, and matches a slightly noisy circle
against the four candidates. Example output:

```
circle, full reconstruction mean error: 1.52e-15
circle, 5-descriptor reconstruction mean error: 1.98e-15
  (a circle needs only F1, so 5 descriptors are plenty)
square, 5-descriptor reconstruction mean error: 1.3193
  (a square's corners live in the high frequencies, so truncation rounds them off)
distance circle vs ellipse:      0.1111
distance circle vs square:       0.1183
distance circle vs triangle:     0.2684
distance circle vs scaled circle (r=25, moved): 3.70e-17
noisy circle query matches: circle (index 0)
  distances: circle=0.0421, ellipse=0.0830, square=0.1214, triangle=0.2490
```

The scaled circle (radius 25, moved to `(100, -50)`) is `~0` away from
the original after normalisation, and the noisy circle still matches
the circle well ahead of the ellipse.

## Run the tests

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/test_fourier_descriptors.py -q
```

17 tests: exact full reconstruction; truncation error growing as
`n_keep` shrinks (circle stays accurate with 5 descriptors, square
does not); translation, scale and rotation invariance of normalised
descriptors; circle closer to ellipse than to square; `match_shape`
picking the right candidate; invalid inputs raising `ValueError`;
determinism; and reconstruction with a different point count.
