# connected_components

Two-pass connected-components labelling with union-find, plus
per-component statistics (area, centroid, bounding box).

## What it does

- `label_components(binary, connectivity=8)` — returns
  `(labels, n_components)`; 0 is background, components are labelled
  1..n contiguously. Supports 4- and 8-connectivity. Accepts boolean
  or 0/1 numeric images.
- `component_stats(labels, n_components)` — list of dicts with
  `label`, `area`, `centroid` (y, x) and `bbox` (x0, y0, x1, y1,
  exclusive upper bounds).

## How it works

First pass: scan top-to-bottom, left-to-right, assigning provisional
labels and recording equivalences between neighbouring labels in a
union-find structure. Second pass: resolve each provisional label to
its root and relabel contiguously. Filtering by area then drops
single-pixel noise.

## Run

```bash
python connected_components/demo.py
python -m pytest tests/test_connected_components.py -q
```

## Example output

```
Raw components (incl. noise dots): 15
Components with area >= 5: 3
label 4: area=197 centroid=(20.0, 20.0) bbox=(12, 12, 29, 29)
label 5: area=113 centroid=(20.0, 60.0) bbox=(54, 14, 67, 27)
label 8: area=317 centroid=(55.0, 40.0) bbox=(30, 45, 51, 66)
Planted centres (y, x): [(20, 20), (20, 60), (55, 40)]
label 4 nearest planted centre distance: 0.00 px
label 5 nearest planted centre distance: 0.00 px
label 8 nearest planted centre distance: 0.00 px
```
