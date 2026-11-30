# RANSAC Circle Fitting

RANSAC circle fitting for noisy 2-D points with outliers (numpy only).

Random triples of points define candidate circles; the candidate
with the most inliers (points within `threshold` of the circle) wins
and is refined by an algebraic least-squares (Kasa) fit on its
inliers.  `fit_circle_from_3_points` and `fit_circle_least_squares`
are exposed for direct use, and `circle_residuals` gives the
per-point distance from any circle.

## Run

```bash
python ransac_circle_fitting/demo.py
python -m pytest tests/test_ransac_circle_fitting.py -q
```

## Example

```python
from ransac_circle_fitting import ransac_circle_fit

result = ransac_circle_fit(points, threshold=1.5, max_iterations=500)
print(result["center"], result["radius"], result["inlier_count"])
```

Demo on 120 points on a circle (centre (50, 40), radius 25, noise
sigma 0.5) plus 50 uniform outliers.

## Example output

```
points: 170 (120 on circle + 50 outliers), true centre = (50.0, 40.0), true radius = 25.0
fitted centre = (50.02, 40.09), fitted radius = 24.99
centre error = 0.094, radius error = 0.015
inliers: 122 (120 of the 120 true circle points), after 500 iterations
RANSAC ignores the outliers and recovers the true circle.
```
