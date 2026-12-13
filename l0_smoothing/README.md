# L0 Gradient-Minimization Smoothing

Xu et al. (SIGGRAPH Asia 2011): minimises data fidelity plus lambda times the number of nonzero gradients, by alternating hard-thresholding of gradients with an exact FFT solve. Produces piecewise-constant results with sharpened major edges. Keep images small (<=64x64 in demo/tests) for speed.

## Usage

```python
from l0_smoothing import l0_smoothing

out = l0_smoothing(image, lambda_=0.02)
```

Input: 2-D grayscale float image in `[0, 1]` or `[0, 255]` (scale is
preserved; range parameters are in image intensity units). Output:
float64 array, same shape. Invalid shapes/parameters raise `ValueError`
with a clear message. numpy only.

Parameters: `lambda_` smoothing strength for [0,1] images (typical 0.001-0.1); scale by 255**2 for [0,255] images.

## Demo / tests

```bash
python l0_smoothing/demo.py
python -m pytest tests/test_l0_smoothing.py -q
```
