# susan_corner_detector

SUSAN corner detection: a circular mask (37 pixels, radius 3) is centred
on each pixel and the USAN — the number of mask pixels with brightness
similar to the nucleus — is counted. Corners have a small USAN (about a
quarter of the mask), edges about half, and flat regions the whole mask,
so the corner response is `g - USAN` when `USAN < g` (default
`g = 0.75 * 37 = 27.75`), followed by non-maximum suppression. No image
derivatives are needed.

## Run

```bash
python susan_corner_detector/demo.py
python -m pytest tests/test_susan_corner_detector.py -q
```

## Example output

```text
USAN at square corner (20, 20): 13 / 37
USAN at square edge centre (20, 35): 22 / 37
USAN in flat white region (35, 35): 37 / 37
USAN in flat black region (5, 5): 37 / 37
max corner response: 14.8
detected corners: 8
  corner at (row=20, col=20) response=14.8
  corner at (row=20, col=49) response=14.8
  corner at (row=49, col=20) response=14.8
  corner at (row=49, col=49) response=14.8
  corner at (row=60, col=60) response=14.8
  corner at (row=60, col=84) response=14.8
  corner at (row=84, col=60) response=14.8
  corner at (row=84, col=84) response=14.8
square corners found (within 3 px): 8 / 8
corners on uniform image: 0
```

All 8 corners of the two synthetic squares are found, each with the
top response of 14.8, and a uniform image yields no corners.

## API

- `usan_area(image, brightness_threshold=27.0, geometric_threshold=None)` — returns `(usan, response)` maps.
- `non_maximum_suppression(response, window_size=5)` — boolean mask of local maxima.
- `detect_corners(image, ...)` — list of `(row, col, response)` sorted by decreasing response.

Only NumPy and the standard library are used.
