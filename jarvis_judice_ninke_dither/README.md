# Jarvis–Judice–Ninke Dithering

Jarvis–Judice–Ninke error diffusion spreads each pixel's quantisation error over twelve neighbours in the next two rows, weights summing to the divisor 48 so all error is diffused. The wide kernel gives smoother gradients and less grain than Floyd–Steinberg, at the cost of more computation and softer edges.

Images are float arrays in [0, 1]; output is binary {0, 1} (numpy only).

## Run

```bash
python jarvis_judice_ninke_dither/demo.py
python -m pytest tests/test_jarvis_judice_ninke_dither.py -q
```

## Example

```python
from jarvis_judice_ninke_dither import jarvis_judice_ninke_dither, make_test_image

image = make_test_image(64, 64)   # gradient + dark circle, in [0, 1]
binary = jarvis_judice_ninke_dither(image)            # {0, 1} uint8, same shape
binary_s = jarvis_judice_ninke_dither(image, serpentine=True)  # mirrored alternate rows
```

Kernel (`.` = current pixel, all weights / 48):

```
    . 7 5
3 5 7 5 3
1 3 5 3 1
```

Demo compares raster and serpentine scans against plain thresholding
on mean, per-pixel MSE, and 8x8 block-mean MSE. Per-pixel MSE always
favours thresholding (nearest binary value per pixel); block-mean MSE
shows error diffusion preserving local tone far better.

## API

- `jarvis_judice_ninke_dither(image, serpentine=False)` → binary {0, 1} uint8
- `KERNEL`, `DIVISOR`, `kernel_weights()` → raw taps and normalised weights
- `plain_threshold(image, threshold=0.5)`, `mse(a, b)`,
  `block_mean_mse(a, b, block=8)`, `make_test_image(height, width)`
- `compare_jarvis_judice_ninke(image, serpentine=False)` → stats dict vs plain thresholding
