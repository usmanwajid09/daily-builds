# Cluster Dot Dithering

Clustered-dot halftone screening for grayscale images in [0, 1],
output binary {0, 1} (numpy only).

This is the classic print halftone: thresholds are ranked by distance
from the centre of each screen cell, so as a gray level brightens the
white region grows outward from the cell centre as one clustered dot
(the black dot shrinks from the outside in). Clustering keeps dots
stable on a printing press, at the cost of a more visible screen
pattern than dispersed Bayer dithering.

## Run

```bash
python cluster_dot_dithering/demo.py
python -m pytest tests/test_cluster_dot_dithering.py -q
```

## Example

```python
from cluster_dot_dithering import cluster_dot_dither, make_test_image

image = make_test_image(64, 64)          # gradient + dark circle
binary = cluster_dot_dither(image, size=4)  # {0, 1} uint8
```

Demo compares 4x4 and 6x6 screens against plain thresholding on mean,
per-pixel MSE, and 8x8 block-mean MSE (local-tone preservation).

## API

- `cluster_matrix(size=4)` → int permutation matrix, `size` in {4, 6},
  lowest thresholds at the cell centre, highest at the corners
- `cluster_thresholds(size=4)` → thresholds in (0, 1)
- `cluster_dot_dither(image, size=4)` → binary {0, 1} uint8
- `plain_threshold(image, threshold=0.5)`, `mse(a, b)`,
  `block_mean_mse(a, b, block=8)`, `make_test_image(height, width)`
- `compare_cluster_dot(image, size=4)` → stats dict vs plain thresholding
