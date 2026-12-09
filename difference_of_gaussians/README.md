# Difference of Gaussians (DoG), from scratch

A tiny DoG blob/edge detector — no OpenCV, just numpy. It subtracts a
wide Gaussian blur from a narrow one, approximating the Laplacian of
Gaussian (the basis of SIFT scale-space extrema), and finds blobs as
extrema across space *and* scale.

## Why

DoG is how SIFT finds keypoints cheaply: instead of convolving with a
LoG kernel at every scale, you blur progressively and subtract
neighbours. Bright blobs give a positive peak, dark blobs a negative
trough, flat regions ~0, and zero crossings trace edges. Separable
Gaussian blur (rows then columns) plus replicate padding keeps it
fast and border-safe.

Images are 2D grayscale arrays: float in `[0, 1]` or `uint8` in
`[0, 255]` — the response scales with amplitude, so scale `threshold`
to match.

## Usage

```bash
python difference_of_gaussians/demo.py
```

```python
import numpy as np
from difference_of_gaussians.dog import detect_blobs, dog_response, zero_crossings

image = np.load("photo_gray.npy")        # 2D grayscale array
blobs = detect_blobs(image, polarity="both", threshold=0.05)
for row, col, sigma, response in blobs:  # sorted by |response|
    print(row, col, sigma, response)
edges = zero_crossings(dog_response(image, 1.0, 1.6))
```

`sigmas` sets the scales scanned (default 1–4.1), `ratio` the DoG
sigma ratio (default 1.6, the SIFT value), `polarity` selects bright,
dark, or both blob types. SIFT's Hessian edge rejection
(`edge_ratio`) plus greedy non-maximum suppression (`nms_factor`)
remove the rim extrema a hard-edged disc would otherwise produce
around its true centre. `gaussian_blur` / `gaussian_kernel1d` are
exposed as building blocks.

## Run tests

```bash
python -m pytest tests/test_difference_of_gaussians.py -v
```
