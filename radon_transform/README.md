# Radon Transform

Radon transform from scratch (numpy only — no scipy, cv2 or skimage):
rotate-and-sum projections, the resulting sinogram, and recovery of a
bar phantom's orientation from projection variance.

## How it works

- `rotate_image(image, angle_deg, fill=0.0)` — rotate a 2D image about
  its centre with bilinear interpolation (inverse mapping).
- `radon_transform(image, angles_deg)` — sinogram of shape
  `(len(angles), H)`; row `i` is the image rotated by `-angles[i]`
  degrees and summed along rows, i.e. the line-integral projection
  for that angle.
- `estimate_bar_angle(image, angles_deg=None)` — the projection
  profile's variance peaks when the summation lines run along a bar,
  so the angle with maximum profile variance is the bar's orientation.
- `make_bar_phantom(size, angle_deg, length, thickness)` — synthetic
  bright bar on black, rotated by `angle_deg`.

Invalid inputs (non-2D or empty image, non-finite values, empty angle
list, out-of-range phantom parameters) raise `ValueError`.

## How to run

```bash
python radon_transform/demo.py
python -m pytest tests/test_radon_transform.py -q
```

## Example output

```
Phantom shape: (128, 128), true bar angle: 35 degrees
Sinogram shape: (180, 128) (angles x detector bins)
Recovered angle: 35 degrees (error 0 degrees)
```
