# integral_image

Integral (summed-area) image, fast box filtering, and Haar-like
two-rectangle feature evaluation — the workhorse behind Viola–Jones
face detection.

## What it does

- `integral_image(img)` — builds the summed-area table (with a zero
  first row/column) so any rectangle sum costs four lookups.
- `box_sum(ii, x0, y0, x1, y1)` — O(1) sum over a rectangle.
- `box_filter(img, ksize)` — mean filter of odd size via the integral
  image (edge-replicated borders). Independent of window size, unlike
  the naive O(k²) per-pixel version.
- `naive_box_filter(img, ksize)` — direct reference implementation.
- `haar_two_rectangle(ii, x, y, w, h, vertical=True)` — two-rectangle
  Haar-like feature: (sum of first half) − (sum of second half).
  A bright-left / dark-right patch gives a large positive value and
  vice versa.

## How it works

The integral image at (y, x) holds the sum of all pixels above and to
the left of (y, x). A rectangle sum is then
`ii[y1,x1] − ii[y0,x1] − ii[y1,x0] + ii[y0,x0]`. A box filter is just
one rectangle sum per pixel, divided by the window area.

## Run

```bash
python integral_image/demo.py
python -m pytest tests/test_integral_image.py -q
```

## Example output

```
Image: 40x50, box filter ksize=5
Max abs diff integral vs naive box filter: 0.0
Box filter output range: 67.40 .. 178.12, mean 130.58
Haar two-rectangle (bright-left patch): +36000
Haar two-rectangle (bright-right patch): -36000
Haar feature sign flips with the bright side, as expected.
```
