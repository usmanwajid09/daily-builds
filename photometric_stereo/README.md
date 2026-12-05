# Photometric Stereo

Recover surface normals and albedo from a set of grayscale images of the
same scene taken under different, known light directions — from scratch,
with numpy only (no OpenCV, no scipy, no matplotlib).

## How it works

For a Lambertian (matte) surface, the brightness of a pixel under light
direction **l** is

    I = albedo * max(0, n · l)

where **n** is the unit surface normal and `albedo` is the surface
reflectance. Writing **g** = albedo · **n**, the max() can be dropped for
lit pixels and each pixel satisfies a linear system:

    I = L · g        (L is the N×3 matrix of light directions)

With N ≥ 3 lights this is solved per pixel by least squares
(`np.linalg.pinv`), then split back into:

    albedo = |g|        normal = g / |g|

Pixels with (near) zero intensity have |g| ≈ 0, so the normal is
undefined there; they fall back to (0, 0, 1) instead of producing NaNs.

## Files

- `stereo.py` — `photometric_stereo()`, `synthetic_sphere_images()`,
  `mean_angular_error()`, `render_normal_map()`
- `demo.py` — synthetic-sphere demo, runnable from any directory
- `__init__.py` — exports the public functions

## Run

```bash
# from anywhere
python photometric_stereo/demo.py

# tests (from the repo root)
pytest tests/test_photometric_stereo.py -v
```

## Example output

```
Images: 5 lights, 64x64 pixels
Evaluated pixels: 3024 of 3024 on-sphere pixels (lit by >= 3 lights)
Mean angular error: 0.0000 degrees
Mean albedo error:  0.000000
Mean recovered albedo (sphere): 0.8000 (true: 0.8)
Normal map: shape (64, 64, 3), dtype uint8, range [2, 255]
```

On the synthetic sphere the recovery is essentially exact (error ~0°),
because the images are generated from the very Lambertian model the
solver inverts. On real photos, expect a few degrees of error from
shadows, specular highlights, and sensor noise.
