# Emboss Filter

Stamped-metal emboss effect for RGB images (numpy only).

The image is converted to ITU-R 601 luminance and convolved with the
directional kernel

```
[[-1, -1,  0],
 [-1,  0,  1],
 [ 0,  1,  1]]
```

The kernel sums to zero, so flat areas respond with 0 and become
mid-gray after the +0.5 bias, while edges get a bright side and a
dark side as if lit from one direction. `strength` scales the edge
response. The output is grayscale (R == G == B).

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind.

## Run

```bash
python emboss_filter/demo.py
python -m pytest tests/test_emboss_filter.py -q
```

## Example

```python
from emboss_filter import apply_emboss, make_test_image

image = make_test_image(64, 64)      # gradients + disc, float in [0, 1]
out = apply_emboss(image)            # mid-gray flats, lit edges
strong = apply_emboss(image, strength=2.0)
print(out.mean(), out.std())         # mean near 0.5
```

## API

- `apply_emboss(image, strength=1.0)` → grayscale embossed image
- `emboss_kernel()` → the 3x3 kernel (a copy, sums to zero)
- `luminance(image)` → 2D ITU-R 601 luminance
- `convolve2d(gray, kernel)` → same-shape convolution, edge padding
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image
