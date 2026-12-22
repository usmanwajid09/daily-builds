# Stained Glass Filter

Stained-glass panes (numpy only). The image is partitioned into
Voronoi cells around `n_cells` seeded random points — every pixel
belongs to its nearest seed point. Each cell is filled with the mean
colour of the original pixels it covers (one flat pane of glass),
and cell borders are painted dark `lead_value` grey, like the lead
came holding real stained glass together. `lead_width` thickens the
leading; 0 removes it.

The same `seed` always gives the same cells. `n_cells=1` turns the
whole image into its mean colour with no lead lines.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output has the same shape, mirroring the input kind.

## Run

```bash
python stained_glass_filter/demo.py
python -m pytest tests/test_stained_glass_filter.py -q
```

## Example

```python
from stained_glass_filter import apply_stained_glass, make_test_image, unique_colour_count

image = make_test_image(64, 64)          # gradients + disc, float in [0, 1]
window = apply_stained_glass(image, n_cells=60, seed=0)
print(unique_colour_count(image), "->", unique_colour_count(window))
```

## API

- `apply_stained_glass(image, n_cells=60, seed=0, lead_width=1, lead_value=0.05)` → same-shape stained glass
- `voronoi_labels(shape, n_cells=60, seed=0)` → HxW nearest-seed label image
- `lead_mask(labels, lead_width=1)` → boolean cell-border mask
- `unique_colour_count(image)` → distinct colours (grey values if HxW)
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
