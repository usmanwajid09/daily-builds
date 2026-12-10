# Douglas-Peucker Polygon Simplification, from scratch

Ramer-Douglas-Peucker simplification with numpy only: open polylines
(endpoints always kept), closed polygon rings, and a perpendicular
distance helper.

## Why

Contours traced from pixels have far more points than the shape needs.
Douglas-Peucker recursively keeps the point farthest from the chord
between the current endpoints while that distance exceeds `epsilon`,
so every discarded point lies within `epsilon` of the simplified
result — a compact polygon with a guaranteed error bound.

Closed polygons: a repeated closing point is dropped, the ring is
split at the point farthest from the first point, and the result is
returned without repeating the first point.

## Usage

```bash
python douglas_peucker_polygon/demo.py
```

```python
import numpy as np
from douglas_peucker_polygon.douglas_peucker import simplify_polygon

theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
circle = np.column_stack([50 * np.cos(theta), 50 * np.sin(theta)])
print(len(simplify_polygon(circle, epsilon=2.0)))  # a coarse polygon
```

## Run tests

```bash
python -m pytest tests/test_douglas_peucker_polygon.py -v
```
