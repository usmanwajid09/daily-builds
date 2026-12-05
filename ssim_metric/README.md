# SSIM Metric

SSIM (Structural Similarity Index Measure) from scratch, using **numpy only** — no OpenCV, scipy, or matplotlib.

## What it does

Compares two grayscale images and scores how similar they are, the way human vision judges similarity: by structure, not just per-pixel error.

- `ssim(img1, img2)` — mean SSIM in [-1, 1]; 1.0 = identical, 0 = unrelated.
- `ssim_map(img1, img2)` — the full per-pixel SSIM map (same shape as the inputs), so you can see *where* two images differ.
- `psnr(img1, img2)` — peak signal-to-noise ratio in dB; `inf` for identical images.
- `multiscale_ssim(img1, img2, levels=3)` — MS-SSIM, which repeats the comparison at coarser scales.
- `compare_images(img1, img2)` — convenience dict with `'ssim'`, `'psnr'`, and `'msssim'` keys.
- `gaussian_kernel_1d(size=11, sigma=1.5)` — the normalised 1D Gaussian kernel used for the local windows.

## How it works

For each pixel, SSIM looks at a local Gaussian-weighted window (11x11, sigma 1.5 by default) and combines three terms:

- **Luminance** — compares local means: `(2*mu1*mu2 + C1) / (mu1^2 + mu2^2 + C1)`
- **Contrast** — compares local variances (standard deviations).
- **Structure** — compares the local covariance (correlation) between the two windows.

The full formula is `SSIM = l * cs`, where `cs` bundles contrast and structure. The constants `C1 = (k1*L)^2` and `C2 = (k2*L)^2` (with `L = data_range`, default 255) keep the division stable in flat regions. The local means/variances are computed with a separable Gaussian filter (rows then columns, reflection padding at the borders), implemented with numpy only.

**MS-SSIM** downsamples both images by 2 (2x2 block averaging) per level, keeps the contrast/structure term at every scale, and takes the luminance term only at the coarsest scale. Scales are combined with the standard weights (0.0448, 0.2856, 0.3001, 0.2363, 0.1333), truncated and renormalised to the requested number of levels.

## How to run

```bash
# Demo (runs from any directory)
python ssim_metric/demo.py

# Tests (from the repo root)
pytest tests/test_ssim_metric.py
```

## Example output

```
identical            SSIM=1.0000  PSNR=inf dB  MS-SSIM=1.0000
noisy (sigma=15)     SSIM=0.3582  PSNR=24.82 dB  MS-SSIM=0.7713
blurred (5x5 box)    SSIM=0.9221  PSNR=23.93 dB  MS-SSIM=0.9664
```

Identical images score a perfect 1.0 / infinite PSNR. Gaussian noise hurts structure a lot (SSIM ~0.36), while a mild blur keeps most structure (SSIM ~0.92) even though its PSNR is slightly lower — exactly why SSIM is preferred over PSNR for judging perceived quality.
