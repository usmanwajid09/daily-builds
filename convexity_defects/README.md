# Convexity Defects

Convex-hull and convexity-defect analysis of a 2-D contour (numpy
only). The hull is computed with a Graham scan written from scratch
(lowest pivot, sort by polar angle, cross-product stack). A
convexity defect is a place where the contour dips inwards from a
hull edge: for each hull edge, the contour points between its two
endpoints are examined and the farthest one (perpendicular distance
= defect depth) is reported when it is deeper than a threshold.

## Run

```bash
python convexity_defects/demo.py
python -m pytest tests/test_convexity_defects.py -q
```

## Example

```python
from convexity_defects import convex_hull, convexity_defects

hull = convex_hull(contour)                       # (M, 2), CCW order
defects = convexity_defects(contour, hull=hull)   # list of dicts
for d in defects:
    print(d["farthest"], d["depth"])              # deepest point, depth in px
```

Demo on a synthetic five-pointed star (outer radius 30, inner
radius 12, boundary sampled densely in order).

## Example output

```
star contour: 120 points, hull vertices: 5
hull vertices (x, y): (40.0, 10.0), (68.5, 30.7), (57.6, 64.3), (22.4, 64.3), (11.5, 30.7)
convexity defects: 5
  farthest (47.1, 30.3) depth 12.27 px, between (40.0, 10.0) and (68.5, 30.7)
  farthest (51.4, 43.7) depth 12.27 px, between (68.5, 30.7) and (57.6, 64.3)
  farthest (40.0, 52.0) depth 12.27 px, between (57.6, 64.3) and (22.4, 64.3)
  farthest (28.6, 43.7) depth 12.27 px, between (22.4, 64.3) and (11.5, 30.7)
  farthest (32.9, 30.3) depth 12.27 px, between (11.5, 30.7) and (40.0, 10.0)
A five-pointed star has exactly five concave vertices, and each one is reported as a defect.
```
