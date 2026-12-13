# Fast Global Smoother

Min et al. (IEEE TIP 2014): approximates global WLS smoothing by alternating exact 1-D WLS solves (Thomas algorithm, vectorised over rows/columns) along rows and columns with a geometric lambda schedule.

## Usage

```python
from fast_global_smoother import fast_global_smoother

out = fast_global_smoother(image, lambda_=100.0, sigma=0.1, iterations=3)
```

Input: 2-D grayscale float image in `[0, 1]` or `[0, 255]` (scale is
preserved; range parameters are in image intensity units). Output:
float64 array, same shape. Invalid shapes/parameters raise `ValueError`
with a clear message. numpy only.

Parameters: `lambda_` smoothing strength, `sigma` intensity scale separating texture from edges, `iterations` row/column alternations.

## Demo / tests

```bash
python fast_global_smoother/demo.py
python -m pytest tests/test_fast_global_smoother.py -q
```
