# Vignette Filter

Radial corner-darkening for RGB images (numpy only).

The image is multiplied by a mask that is 1 at the centre and falls
to `1 - strength` at the corners:

```
mask = 1 - strength * r ** falloff
```

where `r` is the normalised distance from the centre (0 at the
centre, 1 at the corners). Higher `falloff` keeps the centre bright
longer and drops the corners faster; `strength=1` makes the corners
fully black. The centre pixel is never darkened.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind.

## Run

```bash
python vignette_filter/demo.py
python -m pytest tests/test_vignette_filter.py -q
```

## Example

```python
from vignette_filter import apply_vignette, make_test_image, vignette_mask

image = make_test_image(65, 65)          # gradients + disc, float in [0, 1]
out = apply_vignette(image, strength=0.6, falloff=2.0)
mask = vignette_mask(65, 65, strength=0.6)
print(mask[32, 32], mask[0, 0])          # 1.0 centre, 0.4 corner
```

## API

- `apply_vignette(image, strength=0.6, falloff=2.0)` → darkened image
- `vignette_mask(height, width, strength=0.6, falloff=2.0)` → (H, W) mask
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
