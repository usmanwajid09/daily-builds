# Duotone Filter

Two-colour gradient mapping for RGB images (numpy only). Luminance
is mapped onto a straight line between a shadow colour and a
highlight colour:

```
lum = 0.299*R + 0.587*G + 0.114*B
out = shadow + lum**gamma * (highlight - shadow)
```

`gamma > 1` darkens midtones, `gamma < 1` brightens them. Black
shadow / white highlight gives plain grayscale.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1].
Endpoint colours are RGB triples of floats in [0, 1]. The output
mirrors the input kind.

## Run

```bash
python duotone_filter/demo.py
python -m pytest tests/test_duotone_filter.py -q
```

## Example

```python
from duotone_filter import apply_duotone, make_test_image

image = make_test_image(64, 64)      # gradients + disc, float in [0, 1]
out = apply_duotone(image, shadow=(0.05, 0.1, 0.35),
                    highlight=(0.98, 0.85, 0.55), gamma=1.2)
```

## API

- `apply_duotone(image, shadow, highlight, gamma=1.0)` → duotone image
- `luminance(image)` → HxW Rec. 601 luminance in [0, 1]
- `duotone_palette(steps=5, shadow, highlight)` → gradient colours
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
