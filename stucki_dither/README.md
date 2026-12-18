# Stucki Dithering

Stucki error diffusion spreads each pixel's quantisation error over twelve neighbours in the next two rows, weights summing to the divisor 42 so all error is diffused. It is a power-of-two-friendly variant of Jarvis–Judice–Ninke (weights 8/4/2/1) with similarly smooth gradients and clean tones.

Images are float arrays in [0, 1]; output is binary {0, 1} (numpy only).

## Run

```bash
python stucki_dither/demo.py
python -m pytest tests/test_stucki_dither.py -q
```

## Example

```python
from stucki_dither import stucki_dither, make_test_image

image = make_test_image(64, 64)   # gradient + dark circle, in [0, 1]
binary = stucki_dither(image)            # {0, 1} uint8, same shape
binary_s = stucki_dither(image, serpentine=True)  # mirrored alternate rows
```

Kernel (`.` = current pixel, all weights / 42):

```
    . 8 4
2 4 8 4 2
1 2 4 2 1
```

Demo compares raster and serpentine scans against plain thresholding
on mean, per-pixel MSE, and 8x8 block-mean MSE. Per-pixel MSE always
favours thresholding (nearest binary value per pixel); block-mean MSE
shows error diffusion preserving local tone far better.

## API

- `stucki_dither(image, serpentine=False)` → binary {0, 1} uint8
- `KERNEL`, `DIVISOR`, `kernel_weights()` → raw taps and normalised weights
- `plain_threshold(image, threshold=0.5)`, `mse(a, b)`,
  `block_mean_mse(a, b, block=8)`, `make_test_image(height, width)`
- `compare_stucki(image, serpentine=False)` → stats dict vs plain thresholding
