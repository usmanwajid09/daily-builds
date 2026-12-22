# Pointillism Filter

Pointillist dot painting (numpy only). Dot centres sit on a regular
grid (`dot_spacing` pixels apart) displaced by a seeded random jitter,
so the layout is organic but reproducible. Each dot takes the mean
colour of its grid cell, and its radius grows with the cell's darkness
(55%-100% of `radius`, default `0.45 * dot_spacing`): light cells get
small dots with more paper showing through, dark cells get fat dots
that nearly merge. Unpainted pixels keep the `paper` colour (white by
default).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxWx3 RGB, mirroring the input kind.

## Run

```bash
python pointillism_filter/demo.py
python -m pytest tests/test_pointillism_filter.py -q
```

## Example

```python
from pointillism_filter import apply_pointillism, paper_coverage, make_test_image

image = make_test_image(64, 64)      # gradients + dark disc, float in [0, 1]
dots = apply_pointillism(image, dot_spacing=6, jitter=0.5, seed=0)
print(paper_coverage(dots))          # share of pixels still bare paper
```

## API

- `apply_pointillism(image, dot_spacing=6, radius=None, jitter=0.5, seed=0, paper=(1, 1, 1))` → HxWx3 dot painting
- `sample_dots(image, dot_spacing=6, radius=None, jitter=0.5, seed=0)` → `(centers, colours, radii)` arrays
- `paper_coverage(rendered, paper=(1, 1, 1))` → bare-paper pixel share
- `to_grayscale(image)` → HxW float grayscale in [0, 1]
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
