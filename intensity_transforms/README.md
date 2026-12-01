# Intensity Transforms

Classic point operations for grayscale images (numpy only): the
logarithmic transform, the power-law (gamma) transform, a
piecewise-linear contrast stretch, and bit-plane slicing.

- **Log** (`s = c * log(1 + r)`) stretches dark values apart and
  compresses bright ones — useful for images whose interesting detail
  sits in the shadows.
- **Gamma** (`s = 255 * (r / 255) ** gamma`) brightens the image for
  `gamma < 1` and darkens it for `gamma > 1`.
- **Contrast stretch** maps a chosen input range `[r1, r2]` linearly
  onto a chosen output range `[s1, s2]`, so a narrow low-contrast
  band can be spread across the full 0–255 range.
- **Bit-plane slicing** extracts one bit (0–7) of every pixel as a
  0/255 image; the high planes carry most of the visible structure.

## Run

```bash
python intensity_transforms/demo.py
python -m pytest tests/test_intensity_transforms.py -q
```

## Example

```python
from intensity_transforms import log_transform, gamma_transform, contrast_stretch, bit_plane

bright = gamma_transform(image, 0.5)          # gamma < 1 brightens
stretched = contrast_stretch(image, 100, 140, 0, 255)
top_plane = bit_plane(image, 7)               # most significant bit
```

Demo on a synthetic 60×80 low-contrast image (values ~100–140,
a dark square and a bright disc, plus noise).

## Example output

```
input (low contrast): min=96.2 max=143.3 mean=120.2 std=12.3
log transform       : min=210.5 max=228.6 mean=220.4 std=4.7
gamma 0.5 (brighter): min=156.6 max=191.2 mean=174.8 std=9.0
gamma 2.0 (darker)  : min=36.3 max=80.6 mean=57.3 std=11.6
contrast stretch    : min=0.0 max=255.0 mean=128.7 std=78.2
bit plane 7 set pixels: 1601 (values >= 128)
bit plane 0 set pixels: 2452 (odd-valued pixels)
Log and gamma reshape the histogram; the contrast stretch spreads the narrow 100-140 band across the full 0-255 range.
```
