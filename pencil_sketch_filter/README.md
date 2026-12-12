# pencil_sketch_filter

Turn a photo into a pencil sketch with the classic invert-blur-dodge recipe:

1. grayscale `g` (Rec. 601 luminance),
2. invert and Gaussian-blur: `b = blur(1 − g)`,
3. colour-dodge blend: `sketch = g / (1 − b)`, clipped to `[0, 1]`.

Flat areas dodge to near-white (blank paper); edges and texture, where the
blurred inverse is darker than the local gray, leave dark strokes.

## Usage

```python
from pencil_sketch_filter.pencil_sketch_filter import (
    pencil_sketch, colour_pencil_sketch)
sketch = pencil_sketch(img, sigma=6, shade=1.2)        # 2-D result
colour = colour_pencil_sketch(img, sigma=6)            # pale colour tint
```

- `HxW` or `HxWx3` input for the grayscale sketch; colour version needs
  `HxWx3`. `uint8` (0–255) or float in `[0, 1]`; output scale matches input.
- `sigma` sets stroke softness (blur radius ≈ 3σ); `shade` is a gamma on the
  result — above 1 darkens strokes, below 1 lightens them.
- Building blocks exposed: `to_grayscale`, `gaussian_kernel`,
  `gaussian_blur` (separable), `dodge_blend`.

Run `demo.py` on a synthetic scene; tests live in
`tests/test_pencil_sketch_filter.py`.
