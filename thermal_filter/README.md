# Thermal Filter

Thermal-camera false colour (numpy only). Luminance is treated as
temperature and mapped through a palette lookup table: cold pixels
black, then purple, red, orange, yellow, white-hot. Built-in palettes
are `iron` (ironbow) and `rainbow`; a custom palette is a sequence of
(r, g, b) colours (spaced evenly) or (position, (r, g, b)) stops from
0.0 to 1.0. `gamma` reshapes the response before the lookup
(gamma > 1 pushes mid-tones colder, gamma < 1 hotter).

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output is always HxWx3 RGB, mirroring the input kind.

## Run

```bash
python thermal_filter/demo.py
python -m pytest tests/test_thermal_filter.py -q
```

## Example

```python
from thermal_filter import apply_thermal, palette_lut, make_test_image

image = make_test_image(64, 64)      # gradients + dark disc, float in [0, 1]
print(apply_thermal(image, palette="iron", gamma=1.0).shape)
print(palette_lut("rainbow", size=256).shape)   # (256, 3)
```

## API

- `apply_thermal(image, palette="iron", gamma=1.0)` → HxWx3 false-colour image
- `palette_lut(palette="iron", size=256)` → size x 3 lookup table, cold → hot
- `temperature_map(image, gamma=1.0)` → HxW temperature in [0, 1]
- `mean_temperature(image, gamma=1.0)` → mean temperature in [0, 1]
- `PALETTES` → the named palettes' colour stops
- `to_grayscale(image)`, `make_test_image(height=64, width=64)`
