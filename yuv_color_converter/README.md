# yuv_color_converter

RGB ↔ YUV (BT.601) conversion plus 4:2:0 chroma subsampling /
upsampling — from scratch with numpy only.

**Convention:** full-range BT.601 (analogue YUV, not offset digital
YCbCr). RGB is an HxWx3 float array in `[0, 255]`; `Y` lies in
`[0, 255]`, `U`/`V` are centred on 0 (grey has `U = V = 0`). Outputs
are new float64 arrays; inputs are never modified.

## How it works

```
Y =  0.299 R + 0.587 G + 0.114 B      R = Y + 1.140 V
U =  0.492 (B - Y)                    G = Y - 0.395 U - 0.581 V
V =  0.877 (R - Y)                    B = Y + 2.032 U
```

Vision is far more sensitive to luma (`Y`) detail than chroma
(`U`/`V`) detail, so 4:2:0 keeps `Y` at full resolution and averages
chroma over each 2×2 block: 1.5 samples/pixel instead of 3.
`subsample_420` returns the `(Y, U, V)` planes, `upsample_420`
replicates each chroma sample back over its block, and
`chroma_subsample_roundtrip` does RGB → 4:2:0 → RGB in one call.

## Usage

```python
from yuv_color_converter.yuv_color_converter import (
    rgb_to_yuv, yuv_to_rgb, subsample_420, upsample_420,
    chroma_subsample_roundtrip, psnr)

yuv = rgb_to_yuv(rgb)
y, u, v = subsample_420(yuv)          # Y full size, U/V half size
approx = yuv_to_rgb(upsample_420(y, u, v))
print(psnr(rgb, approx))
```

Invalid inputs (not HxWx3, empty, non-finite, RGB outside `[0, 255]`,
odd dimensions for 4:2:0, mismatched plane sizes) raise `ValueError`
with a message naming the problem.

## Demo

```bash
python yuv_color_converter/demo.py
```

64×64 synthetic colour scene; prints the exact round-trip PSNR, the
4:2:0 plane sizes/saving, and PSNR after subsampling overall, on the
smooth region, and on a single-pixel red/blue checkerboard (the detail
4:2:0 discards).

## Tests

```bash
python -m pytest tests/test_yuv_color_converter.py -q
```
