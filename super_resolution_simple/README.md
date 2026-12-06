# Super Resolution (Simple)

Single-image super-resolution from scratch (numpy + stdlib only — no
scipy, cv2 or matplotlib).

## What it does

Upsamples a low-resolution grayscale or colour image by an integer
factor (2x, 3x, ...) and recovers more detail than plain bilinear
interpolation alone.

## How it works

1. **Bilinear upsampling** — each output pixel blends its four
   nearest input neighbours (`upsample_bilinear`).
2. **Iterative back-projection** — the upsampled image is downsampled
   back to the original size by area averaging; the error against the
   original low-res image is upsampled and added back. Repeating this
   (default 2 iterations) corrects the low-frequency error that
   bilinear interpolation leaves behind, especially around edges.
3. **Light sharpening** — an unsharp mask (image + 0.2 × (image −
   3×3 box blur), the blur implemented as a separable numpy-only
   pass) restores a little edge contrast. The result is clipped to
   the input's value range so sharpening cannot overshoot.

`psnr(a, b)` reports peak signal-to-noise ratio in dB between two
same-shape arrays (inf for identical arrays).

## Run

```bash
python super_resolution_simple/demo.py
python -m pytest tests/test_super_resolution_simple.py -q
```

## Example

Demo: a synthetic 32×32 image (gradient background, bright disc,
dark square, diagonal step edge) is downsampled to 16×16 by 2×2
averaging, then restored to 32×32.

```
original shape:    (32, 32)
low-res shape:     (16, 16)
restored shape:    (32, 32)
bilinear PSNR:     24.19 dB
super-resolve PSNR: 25.64 dB
improvement:       +1.45 dB
restored range:    [25.0, 255.0]
```

Back-projection + sharpening beats plain bilinear upsampling by
1.45 dB on this image.

## API

```python
from super_resolution_simple import (
    upsample_bilinear, sharpen, super_resolve, psnr,
)

up = upsample_bilinear(image, scale=2)          # HxW or HxWxC -> 2H x 2W
sharp = sharpen(image, amount=0.5)              # unsharp mask
restored = super_resolve(image, scale=2, iterations=2)
psnr(original, restored)                        # dB, inf if identical
```

All functions validate their inputs and raise `ValueError` with a
clear message for 1D/empty/non-finite images, `scale < 2` or
non-integer scale, and `iterations < 1`.
