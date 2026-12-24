# tilt_shift_filter

Numpy tilt-shift miniature effect: a sharp horizontal focus band with
Gaussian blur growing smoothly away from it, so a real scene reads as
a tiny model. Blur is a separable Gaussian implemented in numpy; the
effect interpolates between a stack of blurred copies so sigma grows
continuously with distance from the band. Optional saturation boost
for the vivid miniature look.

Images are float arrays in `[0, 1]`, `H x W` or `H x W x C`
(C = 1, 3 or 4). Input is never modified; output keeps the shape.

## API

- `tilt_shift(image, focus_center=0.5, focus_width=0.25, feather=0.25, max_sigma=4.0, saturation=1.0)`
  — centre/width/feather are fractions of the height; rows inside the
  band stay pixel-identical (saturation aside), rows a `feather`
  beyond it get `max_sigma`.
- `gaussian_blur(image, sigma)` / `box_blur(image, radius)` — the
  underlying separable blurs (edge-replicated padding).
- `blur_mask(height, focus_center, focus_width, feather)` — per-row
  blur amount in `[0, 1]` (smoothstep outside the band).

Invalid shapes, values outside `[0, 1]`, non-finite pixels and
out-of-range parameters raise `ValueError` with a clear message.

## Demo

```bash
python tilt_shift_filter/demo.py
```

## Tests

```bash
python -m pytest tests/test_tilt_shift_filter.py -q
```
