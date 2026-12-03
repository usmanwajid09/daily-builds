# color_segmentation_hsv

HSV colour segmentation from scratch: RGB→HSV conversion, hue /
saturation / value range masks, and the bounding box of the largest
connected region.

## What it does

- `rgb_to_hsv(img)` — vectorised RGB (0–255) to HSV conversion;
  H in [0, 360) degrees, S and V in [0, 1].
- `segment_hsv(img, hue_min, hue_max, sat_min, val_min)` — boolean
  mask of pixels inside the ranges. Hue ranges may wrap around 0
  (e.g. red: 350°–10°).
- `largest_region_bbox(mask)` — `(x0, y0, x1, y1, area)` of the
  largest 4-connected region, or `None` if the mask is empty.

## How it works

HSV separates colour (hue) from lighting (value) and colour purity
(saturation), so a coloured object can be picked out with a hue band
plus minimum saturation/value — grey background has saturation 0 and
is excluded automatically. The largest region is found by flood fill.

## Run

```bash
python color_segmentation_hsv/demo.py
python -m pytest tests/test_color_segmentation_hsv.py -q
```

## Example output

```
Red disc pixel HSV: H=0.0 S=0.86 V=0.86
Blue rect pixel HSV: H=240.0 S=0.86 V=0.86
Background pixel HSV: H=0.0 S=0.00 V=0.50
Red mask pixels: 441 (4.41% of image)
Largest red region bbox (x0, y0, x1, y1, area): (18, 18, 43, 43, 441)
Expected disc bbox: (18, 18, 43, 43) area ~452
Bbox error vs expected: dx0=0 dy0=0 dx1=0 dy1=0
Background excluded: OK
```
