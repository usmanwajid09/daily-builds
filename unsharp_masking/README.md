# unsharp_masking

Sharpen an image by boosting its detail layer:
`sharpened = image + amount * (image - gaussian_blur(image))`.
Pure numpy — the Gaussian blur is two separable 1-D convolutions with
edge-replication padding, implemented here.

Images are float arrays in [0, 1], shape `(H, W)` or `(H, W, C)` with
1–4 channels; results are clipped to [0, 1] and inputs are never
modified.

## API

- `unsharp_mask(image, radius=2, amount=1.0, threshold=0.0, sigma=None)`
  — `radius`/`sigma` set the blur width (halo size), `amount` the
  boost strength (0 = identity), `threshold` ignores detail with
  `|detail| <= threshold` per channel so noise in flat areas is not
  amplified.
- `gaussian_blur(image, radius=2, sigma=None)` — the separable blur.
- `gaussian_kernel(radius, sigma=None)` — normalised 1-D kernel,
  length `2*radius + 1`; `sigma` defaults to `radius / 2`.

Out-of-range values (e.g. 0–255 data), NaN/inf, wrong shapes, bad
radius/amount/threshold/sigma all raise `ValueError` with a specific
message.

## Demo

```bash
python unsharp_masking/demo.py
```

## Tests

```bash
python -m pytest tests/test_unsharp_masking.py -q
```
