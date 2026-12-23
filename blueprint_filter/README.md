# Blueprint Filter

Cyanotype blueprint rendering (numpy only): white linework on a deep
blueprint-blue ground. Luminance is inverted — dark strokes become
bright lines, light paper becomes the `blue_tone` background — and a
Sobel edge overlay brightens outlines toward white, scaled by
`edge_strength` (0 turns the overlay off).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxWx3 RGB, mirroring the input kind.

## Run

```bash
python blueprint_filter/demo.py
python -m pytest tests/test_blueprint_filter.py -q
```

## Example

```python
from blueprint_filter import apply_blueprint, line_coverage, make_test_image

image = make_test_image(64, 64)      # gradients + dark disc, float in [0, 1]
draft = apply_blueprint(image, blue_tone=(0.05, 0.25, 0.65), edge_strength=1.0)
print(line_coverage(draft))          # share of pixels reading as linework
```

## API

- `apply_blueprint(image, blue_tone=(0.05, 0.25, 0.65), edge_strength=1.0)` → HxWx3 blueprint
- `sobel_edge_magnitude(image)` → HxW Sobel magnitude in [0, 1]
- `line_coverage(rendered, blue_tone=(0.05, 0.25, 0.65))` → linework pixel share
- `DEFAULT_BLUE` → the default background blue
- `to_grayscale(image)`, `make_test_image(height=64, width=64)`
