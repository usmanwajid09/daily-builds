# Census Transform, from scratch

Census-transform encoding and census-based stereo disparity with
numpy only. Each pixel's neighbourhood becomes a bit string (bit = 1
when that neighbour is darker than the centre), and matching is by
Hamming distance.

## Why

The census transform (Zabih & Woodfill, 1994) keeps only the
*relative order* of intensities, so it is invariant to gain, offset
and gamma changes between cameras — exactly what breaks plain
absolute-difference stereo matching. It remains a standard robust
matching cost in stereo pipelines.

Images are 2D grayscale arrays: float in `[0, 1]` or `uint8` in
`[0, 255]` (only comparisons are used). Codes are `uint64`, same
shape as the image, replicate-padded at borders; windows are odd
`(height, width)` with at most 64 neighbours. Bit order is row-major
skipping the centre, first neighbour most significant.

## Usage

```bash
python census_transform/demo.py
```

```python
import numpy as np
from census_transform.census import census_transform, compute_disparity

left = np.load("left_gray.npy")          # 2D grayscale arrays
right = np.load("right_gray.npy")
codes = census_transform(left, window=(5, 5))
disparity = compute_disparity(left, right, max_disparity=32, window=(5, 5))
```

Disparity follows the rectified-stereo convention (a point appears
shifted left in the right image); larger disparity = closer surface.
Winner-take-all only — no spatial regularisation, so flat regions
will be noisy. `census_cost_volume` exposes the full cost volume.

## Run tests

```bash
python -m pytest tests/test_census_transform.py -v
```
