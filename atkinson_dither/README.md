# Atkinson Dithering

Atkinson error diffusion: each pixel's quantisation error is spread to six neighbours at 1/8 each, so only 6/8 of the error is diffused and 2/8 is discarded. That deliberate loss boosts contrast — highlights and shadows render cleaner than Floyd–Steinberg, at the cost of some shadow detail and a slightly less exact mean tone.

Images are float arrays in [0, 1]; output is binary {0, 1} (numpy only).

## Run

```bash
python atkinson_dither/demo.py
python -m pytest tests/test_atkinson_dither.py -q
```

## Example

```python
from atkinson_dither import atkinson_dither, make_test_image

image = make_test_image(64, 64)   # gradient + dark circle, in [0, 1]
binary = atkinson_dither(image)            # {0, 1} uint8, same shape
binary_s = atkinson_dither(image, serpentine=True)  # mirrored alternate rows
```

Kernel (`.` = current pixel, each tap 1/8):

```
. 1 1
1 1 1
  1
```

Weights sum to 6/8, not 1 — the discarded quarter is the point.

Demo compares raster and serpentine scans against plain thresholding
on mean, per-pixel MSE, and 8x8 block-mean MSE. Per-pixel MSE always
favours thresholding (nearest binary value per pixel); block-mean MSE
shows error diffusion preserving local tone far better.

## API

- `atkinson_dither(image, serpentine=False)` → binary {0, 1} uint8
- `KERNEL`, `DIVISOR`, `kernel_weights()` → raw taps and normalised weights
- `plain_threshold(image, threshold=0.5)`, `mse(a, b)`,
  `block_mean_mse(a, b, block=8)`, `make_test_image(height, width)`
- `compare_atkinson(image, serpentine=False)` → stats dict vs plain thresholding
