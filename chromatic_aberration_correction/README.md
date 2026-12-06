# Chromatic Aberration Correction

Lateral chromatic aberration correction from scratch (numpy + stdlib
only, no scipy / OpenCV / matplotlib).

A camera lens bends different wavelengths by different amounts, so
the red and blue channels of a photo end up radially magnified (or
shrunk) relative to green. Bright edges then show coloured fringes.
This program estimates each channel's radial scale from the image
itself and resamples the channels back into alignment with green.

## How it works

- **Radial resampling** — `resample_channel(channel, scale, centre)`
  maps each output pixel at offset `d` from the centre to the input
  at offset `d / scale`, using bilinear interpolation with edge
  clamping. `scale > 1` expands the channel outward, `scale < 1`
  shrinks it toward the centre, `scale == 1` is the identity.
- **Scale estimation** — `estimate_scale(image, channel)` tries a
  grid of scales (0.98–1.02, step 0.001), resamples the red or blue
  channel by each, and scores it against green by gradient-weighted
  mean squared difference computed on edge/high-gradient pixels
  only, so flat areas cannot dominate. The best grid scale is
  refined by a parabolic fit. The returned scale is the *correction*
  factor: a channel magnified by `m` is corrected by `1 / m`.
- **Correction** — `correct_chromatic_aberration(image)` estimates
  the red and blue scales, resamples both channels about the image
  centre, and leaves green untouched. Returns
  `(corrected_image, {'red': s_r, 'blue': s_b})` with the input's
  shape and dtype preserved.
- `apply_chromatic_aberration(image, red_scale, blue_scale)` applies
  a synthetic aberration (for demos and tests) by resampling red by
  `red_scale` and blue by `blue_scale`.

## Run

```bash
python chromatic_aberration_correction/demo.py
python -m pytest tests/test_chromatic_aberration_correction.py -q
```

## Example

Demo on a synthetic 96×128 image (bright shapes with soft edges on
a dark background), aberrated with red ×1.015 and blue ×0.985, then
corrected:

```
image shape: (96, 128, 3) dtype: uint8
true red scale applied:      1.015
estimated red scale:         0.9853 (expected 1/1.015 = 0.9852)
true blue scale applied:     0.985
estimated blue scale:        1.0154 (expected 1/0.985 = 1.0152)
mean |red - green| before:   3.34
mean |red - green| after:    0.98
reduction factor:            3.4x
mean |blue - green| before:  3.30
mean |blue - green| after:   0.96
```

The estimated scales land within ~0.0002 of the true correction
factors, and the mean red–green misalignment drops 3.4×. The small
residual is interpolation blur from resampling twice, not remaining
misalignment.
