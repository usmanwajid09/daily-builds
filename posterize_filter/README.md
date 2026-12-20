# Posterize Filter

Colour quantization for RGB images (numpy only). Each channel is
snapped to a small number of equally spaced levels, turning smooth
gradients into flat bands like a screen-printed poster:

```
out = round(v * (levels - 1)) / (levels - 1)
```

`levels=2` gives at most 8 colours, `levels=4` at most 64. The
endpoints 0 and 1 are always preserved, and large `levels` approach
the identity.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind.

## Run

```bash
python posterize_filter/demo.py
python -m pytest tests/test_posterize_filter.py -q
```

## Example

```python
from posterize_filter import apply_posterize, make_test_image, unique_colour_count

image = make_test_image(64, 64)      # gradients + disc, float in [0, 1]
out = apply_posterize(image, levels=4)
print(unique_colour_count(out))      # <= 64
```

## API

- `apply_posterize(image, levels=4)` → posterized image
- `posterize_curve(values, levels=4)` → quantization of [0, 1] values
- `unique_colour_count(image)` → number of distinct RGB colours
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
