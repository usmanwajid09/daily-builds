# Watercolor Filter

Loose watercolor effect (numpy only), in three steps:

1. **Edge-preserving smoothing** — bilateral-style iterations:
   neighbours whose colour differs a lot get almost no weight, so
   washes flatten while edges stay put (`sigma_color` sets "a lot").
2. **Edge darkening** — pigment pools along edges, so pixels near a
   strong luminance gradient darken by up to `edge_strength`.
3. **Quantisation + paper texture** — every channel snaps to
   `levels` evenly spaced values (flat pigment washes, far fewer
   unique colours), then discrete seeded grain (amplitude
   `texture`) adds the paper feel.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output has the same shape, mirroring the input kind. The
texture is seeded, so results are deterministic.

## Run

```bash
python watercolor_filter/demo.py
python -m pytest tests/test_watercolor_filter.py -q
```

## Example

```python
from watercolor_filter import apply_watercolor, make_test_image, unique_colour_count

image = make_test_image(64, 64)          # gradients + disc, float in [0, 1]
painting = apply_watercolor(image, levels=7)
print(unique_colour_count(image), "->", unique_colour_count(painting))
```

## API

- `apply_watercolor(image, iterations=4, levels=7, sigma_color=0.15, edge_strength=0.35, texture=0.02, seed=0)` → same-shape painting
- `quantize_colors(image, levels=7)` → channels snapped to `levels` values
- `unique_colour_count(image)` → distinct colours (grey values if HxW)
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
