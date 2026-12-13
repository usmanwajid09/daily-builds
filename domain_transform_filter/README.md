# Domain Transform Filter

Edge-preserving smoothing via the domain transform of Gastal & Oliveira (2011), recursive-filtering approximation. Neighbour distance is stretched by intensity difference, so strong edges are barely blurred while flat regions smooth strongly.

## Usage

```python
from domain_transform_filter import domain_transform_filter

out = domain_transform_filter(image, sigma_s=30.0, sigma_r=0.4, iterations=3)
```

Input: 2-D grayscale float image in `[0, 1]` or `[0, 255]` (scale is
preserved; range parameters are in image intensity units). Output:
float64 array, same shape. Invalid shapes/parameters raise `ValueError`
with a clear message. numpy only.

Parameters: `sigma_s` spatial width in pixels, `sigma_r` range width in intensity units (0.4 for [0,1] images, ~100 for [0,255]), `iterations` recursive passes.

## Demo / tests

```bash
python domain_transform_filter/demo.py
python -m pytest tests/test_domain_transform_filter.py -q
```
