# Oil Painting Filter

Majority-intensity-bin smoothing for RGB images (numpy only), the
classic oil-painting effect:

1. Quantize each pixel's luminance into `levels` intensity bins.
2. In the `(2*radius+1)` window around a pixel, find the most
   common bin (ties go to the darkest).
3. Output the mean colour of the window pixels in that bin.

Flat regions become flat brush strokes and noise is swallowed by
the majority bin, while strong edges survive because pixels across
the edge fall in another bin and are excluded from the average.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind; borders use edge replication.

## Run

```bash
python oil_painting_filter/demo.py
python -m pytest tests/test_oil_painting_filter.py -q
```

## Example

```python
from oil_painting_filter import apply_oil_painting, make_test_image

image = make_test_image(64, 64)      # gradients + disc, float in [0, 1]
out = apply_oil_painting(image, radius=2, levels=10)
```

## API

- `apply_oil_painting(image, radius=2, levels=10)` → painted image
- `intensity_bins(image, levels=10)` → HxW luminance bin indices
- `mean_gradient_magnitude(image)` → roughness measure
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
