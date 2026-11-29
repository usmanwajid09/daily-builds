# image_compression_dct

JPEG-style DCT image compression. A grayscale image is split into 8x8
blocks; each block is transformed with the 2D discrete cosine
transform, quantized with the standard JPEG luminance table scaled by
a quality factor (1–100), then dequantized and inverse-transformed to
reconstruct the image. Quality is reported as PSNR against the
original and as an estimated compression ratio (raw bytes vs. one byte
per non-zero quantized coefficient plus one byte of overhead per
block).

## Run

```bash
python image_compression_dct/demo.py
python -m pytest tests/test_image_compression_dct.py -q
```

## Example output

```text
quality  90: PSNR= 52.01 dB, ratio= 7.95x, non-zero coeffs=451/4096, est. bytes=515 (raw 4096)
quality  50: PSNR= 40.91 dB, ratio=13.09x, non-zero coeffs=249/4096, est. bytes=313 (raw 4096)
quality  10: PSNR= 29.73 dB, ratio=24.98x, non-zero coeffs=100/4096, est. bytes=164 (raw 4096)
reconstructed shape: (64, 64), range 60.0..244.3
PSNR of image vs itself: inf
max abs error at quality 50: 22.1 grey levels
```

Lower quality trades PSNR for compression: quality 10 still holds
29.73 dB at ~25x compression, while quality 90 reaches 52.01 dB at
~8x.

## API

- `compress(image, quality=50)` — returns `(reconstructed, info)`; `info` holds `psnr_db`, `compression_ratio`, `nonzero_coefficients`, `total_coefficients`, `estimated_bytes`.
- `psnr(original, reconstructed, max_value=255.0)` — PSNR in dB (`inf` for identical images).
- `dct2(block)` / `idct2(coeffs)` — 2D DCT-II and its inverse.
- `dct_matrix(n=8)` — orthonormal DCT-II matrix.
- `quantization_table(quality)` — JPEG luminance table scaled for the quality factor.

Only NumPy and the standard library are used.
