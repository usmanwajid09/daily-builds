# detail_enhance_filter

Detail enhancement (the operation behind OpenCV's `detailEnhance`) via
base/detail decomposition:

1. **Base layer** — bilateral-style edge-preserving smoothing: neighbours are
   weighted by spatial distance *and* intensity similarity, so smoothing
   stops at strong edges.
2. **Detail layer** — `image − base` (texture, fine edges, noise).
3. **Recombine** — `base + boost × detail`, clipped to the input range.

Boosting detail this way sharpens texture with far fewer halos than a plain
unsharp mask, because the base never bleeds across edges.

## Usage

```python
from detail_enhance_filter.detail_enhance_filter import detail_enhance
out = detail_enhance(img, boost=2.0, sigma_spatial=2.0, sigma_range=0.1)
```

- Grayscale `HxW` or colour `HxWx3`; `uint8` (0–255) or float input, output
  scale matches. For `uint8`, `sigma_range` is on the 0–255 scale.
- `boost=0` gives the smoothed base, `boost=1` ≈ the original, `>1` enhances.
- `bilateral_smooth` and `base_detail_decomposition` are exposed separately;
  `base + detail` reconstructs the input exactly.

Cost is O(H·W·(2r+1)²) with `r = ceil(2·sigma_spatial)` — fine for small
images, not a fast bilateral approximation.

Run `demo.py` to see texture std grow with boost while the step edge stays
put; tests live in `tests/test_detail_enhance_filter.py`.
