# chamfer_matching

Chamfer-distance template matching. A binary edge map is converted to
a distance transform (two-pass 3-4 chamfer approximation: each pixel
holds its approximate distance to the nearest edge pixel). A template
is a small binary edge pattern; its score at a candidate location is
the mean distance-transform value under the template's edge pixels, so
a perfect alignment scores ~0 and the score grows as the template
drifts from real edges. The best match is the placement with the
lowest score.

## Run

```bash
python chamfer_matching/demo.py
python -m pytest tests/test_chamfer_matching.py -q
```

## Example output

```text
distance at rectangle edge pixel (25, 30): 0.00
distance at image corner (0, 0): 40.36
distance at rectangle centre (35, 50): 9.00
best match at (row=25, col=30) score=0.0000
true rectangle position: (25, 30)
chamfer score at wrong placement (0, 0): 23.6578
wrong placement scores 23.7x worse than the best match
```

The rectangle template is found exactly at its true position with a
score of 0.0000, while a placement in the empty corner scores 23.66.

## API

- `distance_transform(edge_map)` — chamfer distance transform of a binary edge map.
- `chamfer_distance(distance_map, template, top, left)` — mean distance under the template's edge pixels.
- `find_best_match(edge_map, template)` — returns `(top, left, score, score_map)`.

Only NumPy and the standard library are used.
