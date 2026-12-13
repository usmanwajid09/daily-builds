# Weighted Least Squares Filter

Farbman et al. (2008) WLS edge-preserving smoothing: affinities 1/(|gradient|^alpha+eps) stop smoothing across edges; the (I + lambda L)u = I system is solved by hand-written conjugate gradient applying the operator directly (no dense matrix).

## Usage

```python
from weighted_least_squares_filter import weighted_least_squares_filter

out = weighted_least_squares_filter(image, lambda_=0.2, alpha=1.2)
```

Input: 2-D grayscale float image in `[0, 1]` or `[0, 255]` (scale is
preserved; range parameters are in image intensity units). Output:
float64 array, same shape. Invalid shapes/parameters raise `ValueError`
with a clear message. numpy only.

Parameters: `lambda_` smoothing strength (0 = identity), `alpha` edge sensitivity, `eps` affinity floor.

## Demo / tests

```bash
python weighted_least_squares_filter/demo.py
python -m pytest tests/test_weighted_least_squares_filter.py -q
```
