# Bayer Dithering

Recursive Bayer ordered dithering for grayscale images in [0, 1],
output binary {0, 1} (numpy only).

Ordered dithering tiles a threshold matrix over the image; a pixel
turns white when its gray value beats the matrix entry at that
position. The Bayer matrix is built recursively
(`M2n = [[4M, 4M+2], [4M+3, 4M+1]]` from `[[0, 2], [3, 1]]`) so
thresholds are dispersed as evenly as possible — mid-gray becomes a
fine checkerboard whose local average matches the original tone,
instead of the solid black/white split plain thresholding produces.

## Run

```bash
python bayer_dithering/demo.py
python -m pytest tests/test_bayer_dithering.py -q
```

## Example

```python
from bayer_dithering import bayer_dither, bayer_matrix, make_test_image

image = make_test_image(64, 64)      # gradient + dark circle, in [0, 1]
binary = bayer_dither(image, size=4) # {0, 1} uint8, same shape
print(bayer_matrix(2))               # [[0 2] [3 1]]
```

Demo compares 2x2 / 4x4 / 8x8 Bayer against plain thresholding on
mean, per-pixel MSE, and 8x8 block-mean MSE. Per-pixel MSE always
favours thresholding (nearest binary value per pixel); block-mean MSE
shows dithering preserving local tone far better.

## API

- `bayer_matrix(size=4)` → int permutation matrix, `size` in {2, 4, 8}
- `bayer_thresholds(size=4)` → thresholds `(M + 0.5) / size**2` in (0, 1)
- `bayer_dither(image, size=4)` → binary {0, 1} uint8
- `plain_threshold(image, threshold=0.5)`, `mse(a, b)`,
  `block_mean_mse(a, b, block=8)`, `make_test_image(height, width)`
- `compare_bayer(image, size=4)` → stats dict vs plain thresholding
