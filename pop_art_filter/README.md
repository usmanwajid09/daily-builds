# Pop Art Filter

Warhol-style pop art (numpy only). Luminance is posterised into
`levels` flat bands and each band is repainted with one colour from a
bold palette, darkest band first. `pop_art_grid` tiles the image 2x2,
once per palette, like the four-panel silkscreen prints.

Palettes are named (`warhol`, `electric`, `sunset`, `acid`) or a
custom sequence of (r, g, b) colours in [0, 1], darkest to lightest.
When `levels` differs from the palette length the stops are
interpolated, so the darkest and lightest colours stay exact.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxWx3 RGB (2H x 2W for the grid), mirroring
the input kind.

## Run

```bash
python pop_art_filter/demo.py
python -m pytest tests/test_pop_art_filter.py -q
```

## Example

```python
from pop_art_filter import apply_pop_art, pop_art_grid, make_test_image

image = make_test_image(64, 64)      # gradients + dark disc, float in [0, 1]
print(apply_pop_art(image, levels=4, palette="warhol").shape)
print(pop_art_grid(image).shape)     # (128, 128, 3), four palettes
```

## API

- `apply_pop_art(image, levels=4, palette="warhol")` → HxWx3 posterised image
- `pop_art_grid(image, levels=4, palettes=None)` → 2H x 2W four-panel grid
- `resolve_palette(palette="warhol", levels=4)` → levels x 3 band colours
- `luminance_bands(image, levels=4)` → HxW band indices in [0, levels)
- `unique_colours(rendered)` → number of distinct RGB colours
- `PALETTES`, `DEFAULT_GRID_PALETTES` → the named palettes
- `to_grayscale(image)`, `make_test_image(height=64, width=64)`
