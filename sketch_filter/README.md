# Sketch Filter

Pencil-sketch effect via the dodge-blend recipe (numpy only):

1. Convert to grayscale `g`.
2. Invert and blur: `b = box_blur(1 - g)`.
3. Colour-dodge: `out = g / (1 - b)`, clipped to [0, 1] — which
   simplifies to `g / box_blur(g)`.

Flat areas become blank paper (`g / g = 1`) whatever their tone;
near an edge the darker side drops below 1 and draws a pencil
line. Larger `radius` gives broader, softer lines; `strength`
blends toward blank paper.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxW grayscale, mirroring the input kind.

## Run

```bash
python sketch_filter/demo.py
python -m pytest tests/test_sketch_filter.py -q
```

## Example

```python
from sketch_filter import apply_sketch, dark_pixel_fraction, make_test_image

image = make_test_image(64, 64)      # gradients + dark disc, float in [0, 1]
sketch = apply_sketch(image, radius=5, strength=1.0)
print(dark_pixel_fraction(sketch))   # share of pixels that are "ink"
```

## API

- `apply_sketch(image, radius=5, strength=1.0)` → HxW sketch
- `to_grayscale(image)` → HxW float grayscale in [0, 1]
- `box_blur(gray, radius=5)` → separable box blur (cumulative sums)
- `dark_pixel_fraction(sketch, threshold=0.5)` → ink coverage
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
