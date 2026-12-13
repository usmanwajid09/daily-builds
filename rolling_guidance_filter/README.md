# Rolling Guidance Filter

Zhang et al. (ECCV 2014): a Gaussian blur removes small structures, then joint bilateral filtering guided by the previous output progressively restores large edges while texture stays removed.

## Usage

```python
from rolling_guidance_filter import rolling_guidance_filter

out = rolling_guidance_filter(image, sigma_s=3.0, sigma_r=0.1, iterations=4)
```

Input: 2-D grayscale float image in `[0, 1]` or `[0, 255]` (scale is
preserved; range parameters are in image intensity units). Output:
float64 array, same shape. Invalid shapes/parameters raise `ValueError`
with a clear message. numpy only.

Parameters: `sigma_s` spatial width in pixels, `sigma_r` range width in intensity units, `iterations` rolling-guidance rounds.

## Demo / tests

```bash
python rolling_guidance_filter/demo.py
python -m pytest tests/test_rolling_guidance_filter.py -q
```
