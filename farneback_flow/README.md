# Farneback Flow

Farneback-style dense optical flow (numpy only, no OpenCV). Each
image neighbourhood is fitted with a quadratic polynomial by weighted
least squares (polynomial expansion), and the displacement between
the two frames follows from the change in the polynomial
coefficients: `d = -0.5 * A_avg^-1 (b2 - b1)`. A two-level pyramid
handles displacements larger than the expansion window, and the
warp-and-refine loop uses Farneback's own iteration — the second
frame's polynomial coefficients are sampled at the displaced
position `x + d` — so no image resampling blur is involved. A small
Tikhonov term and per-step clipping keep near-singular (flat)
regions from producing wild displacements.

## Run

```bash
python farneback_flow/demo.py
python -m pytest tests/test_farneback_flow.py -q
```

## Example

```python
from farneback_flow import farneback_flow, flow_magnitude

flow = farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2)
speed = flow_magnitude(flow)  # per-pixel speed, shape (H, W)
```

Demo on a synthetic 48×64 textured scene (disc + rectangle with a
sinusoidal texture), shifted by (dx, dy) = (3, 2) pixels:

```
Image size: 48x64, true shift: (3, 2)
Mean flow (interior): (2.37, 1.86)
Mean absolute error (interior): 0.985 px
Interior pixels with error < 1 px: 83.3%
Zero-motion max flow magnitude: 0.0000 px
```

## API

- `polynomial_expansion(image, window=5)` → `(A, b, c)` per-pixel polynomial coefficients
- `farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2)` → `(H, W, 2)` displacement field
- `warp_image(image, flow)` → image bilinearly sampled at `(x + u, y + v)`
- `flow_magnitude(flow)` → per-pixel speed `sqrt(dx^2 + dy^2)`
- `mean_flow_in_mask(flow, mask)` → mean `(dx, dy)` over the masked pixels
