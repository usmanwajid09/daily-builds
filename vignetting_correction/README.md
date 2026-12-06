# vignetting_correction

Detect and correct lens vignetting (darkened image corners) by estimating
a radial flat-field gain map from the image itself — no calibration photo
needed.

## What it does

- `estimate_vignette(image)` — estimates a per-pixel gain map: converts
  the image to luminance, bins pixels by radial distance from the centre,
  takes the 90th percentile per bin as the flat-field estimate (bright
  content should be roughly uniform), smooths the profile, normalises so
  the centre is 1.0, and inverts it. Gain is >= 1 at the corners, ~1 at
  the centre, clipped to a maximum of 3.0.
- `detect_vignetting(image)` — returns `(has_vignette, ratio)`, where
  `ratio` is mean corner luminance (r > 0.8) over mean centre luminance
  (r < 0.25). A vignette is flagged when `ratio < 0.85`.
- `correct_vignetting(image)` — multiplies the image by the estimated
  gain map (clipped to <= 3.0) and returns an image with the same shape
  and dtype, clipped to 0–255.
- `apply_vignette(image, strength)` — helper that synthetically darkens
  corners with a `1 - strength * r**2` falloff, for demos and tests.

Works on 2D grayscale or 3D (HxWxC) colour images. Inputs are validated:
non-2D/3D, empty, or non-finite arrays raise `ValueError`, as does a
`strength` outside [0, 1].

## How it works

Vignetting is (to first order) a purely radial brightness falloff. If the
scene's bright content is roughly uniform, the brightest pixels in each
concentric ring trace the illumination profile directly, so the 90th
percentile per ring is a robust flat-field estimate that ignores dark
objects in the scene. Inverting the smoothed, centre-normalised profile
gives the gain needed to flatten the illumination again.

## How to run

```bash
python vignetting_correction/demo.py
python -m pytest tests/test_vignetting_correction.py -q
```

## Example output

```
Image size: 96x128
Vignette detected: True
Corner/centre ratio before correction: 0.664
Corner/centre ratio after correction:  1.037
Max gain applied: 1.86
Gain at centre: 1.00
Correction improved ratio by: +0.373
```

A strong synthetic vignette (strength 0.5) drops the corner/centre ratio
to 0.664; correction brings it back to 1.037, close to the ideal 1.0.
