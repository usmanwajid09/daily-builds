# Glass Block Filter

Frosted glass bricks (numpy only). The image is divided into square
blocks; every block samples the source shifted by its own seeded
random offset (up to `max_displacement` pixels each way), so straight
lines break up at block boundaries. The displaced pixels are then
blended toward their block's mean colour by `frost`, giving the
milky, blurred look of textured glass.

The same `seed` always gives the same displacement field.
`max_displacement=0` with `frost=0` is the identity, and a flat image
is unchanged under any settings.

Input is HxWx3 RGB or HxW grayscale, uint8 in [0, 255] or float in
[0, 1]. Output has the same shape, mirroring the input kind.

## Run

```bash
python glass_block_filter/demo.py
python -m pytest tests/test_glass_block_filter.py -q
```

## Example

```python
from glass_block_filter import apply_glass_block, make_test_image

image = make_test_image(64, 64)          # gradients + dark disc, float in [0, 1]
frosted = apply_glass_block(image, block_size=8, max_displacement=4, seed=0)
```

## API

- `apply_glass_block(image, block_size=8, max_displacement=4, seed=0, frost=0.35)` → same-shape frosted image
- `displacement_map(shape, block_size=8, max_displacement=4, seed=0)` → per-pixel `(dy, dx)` offsets, constant per block
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
