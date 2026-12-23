# Neon Glow Filter

Neon sign-style glow along image edges (numpy only, from scratch).

Pipeline: Sobel gradients on the grayscale image give an edge-strength
mask (a full black/white step scores 1.0); the mask is blurred with a
separable Gaussian built from scratch (truncated at 3 sigma) to form
the halo; the halo, tinted with a neon colour, is added over the
original image darkened by `background_dim`.

```python
out = apply_neon_glow(image, colour="cyan", sigma=2.0,
                      intensity=1.0, background_dim=0.35)
```

- `colour`: a name from `NEON_COLOURS` (cyan, magenta, pink, lime,
  orange, violet, blue, yellow) or an `(r, g, b)` tuple in [0, 1].
- `sigma`: glow spread; or pass `glow_radius` (halo radius in pixels)
  instead — not both.
- `intensity`: glow brightness scale; `background_dim`: fraction of
  the original kept underneath (0 = black backdrop, 1 = untouched).

Input is HxWx3 RGB or HxW grayscale, float in [0, 1] (uint8 in
[0, 255] also accepted). Output is always HxWx3, mirroring the input
kind. Helpers: `edge_magnitude`, `gaussian_kernel`, `gaussian_blur`,
`to_grayscale`, `make_test_image`.

## Run

```bash
python neon_glow_filter/demo.py
python -m pytest tests/test_neon_glow_filter.py -q
```
