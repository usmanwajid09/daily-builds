# Laplacian Sharpening

Image sharpening with the Laplacian operator (numpy only). The
sharpened image is `image - strength * laplacian(image)`, using a
3×3 Laplacian kernel with a negative centre (`4-neighbour` or
`8-neighbour`). Subtracting the Laplacian boosts local contrast at
edges while leaving flat regions untouched. Works on grayscale (2D)
and RGB (3D) images; the result is clipped to the input value range.

## Run

```bash
python laplacian_sharpening/demo.py
python -m pytest tests/test_laplacian_sharpening.py -q
```

## Example

```python
from laplacian_sharpening import laplacian_sharpen, mean_abs_laplacian

sharpened = laplacian_sharpen(blurred, strength=1.0, kernel="8-neighbour")
print(mean_abs_laplacian(sharpened))  # sharpness score
```

Demo on a synthetic 64×64 image (bright disc + rectangle), blurred
with a hand-rolled 5×5 Gaussian kernel, then sharpened:

```
Image size: 64x64
PSNR blurred vs sharp:   22.91 dB
PSNR sharpened vs sharp: 23.92 dB
Mean |Laplacian| blurred:   10.053
Mean |Laplacian| sharpened: 29.137
Sharpened range: [0.0, 255.0]
RGB sharpened shape: (64, 64, 3), range: [0.0, 255.0]
```

## API

- `laplacian_response(image, kernel="8-neighbour")` → Laplacian response (float64, same shape)
- `laplacian_sharpen(image, strength=1.0, kernel="8-neighbour")` → sharpened image, clipped to the input range
- `mean_abs_laplacian(image, kernel="8-neighbour")` → mean absolute Laplacian response (sharpness score)
- `psnr(reference, other, max_value=255.0)` → dB (inf for identical images)
