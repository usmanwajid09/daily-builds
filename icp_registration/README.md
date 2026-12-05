# ICP Registration

Iterative Closest Point (ICP) point-cloud registration from scratch —
**numpy + stdlib only** (no scipy, no OpenCV, no matplotlib).

Given a `source` point cloud and a `target` point cloud, ICP finds the
rotation `R` and translation `t` that best align the source onto the
target.

## How it works

Each iteration has two steps:

1. **Correspondences (nearest neighbours).** For every (currently
   transformed) source point, find the closest target point by Euclidean
   distance (`nearest_neighbours`, numpy broadcasting in chunks of 256
   points so memory stays bounded).
2. **Kabsch step (best rigid transform).** Given the matched pairs,
   subtract both centroids, form the cross-covariance
   `H = X_centered.T @ Y_centered`, take its SVD `H = U S V.T`, and set
   `R = V @ U.T` — flipping the sign of the last column of `V` if
   `det(R) < 0` so the result is a proper rotation, not a reflection.
   Then `t = centroid_y - R @ centroid_x`. Apply this step transform,
   accumulate it into the total `R, t`, and repeat.

The loop stops when the change in RMS error between iterations falls
below `tolerance` (default `1e-6`) or `max_iterations` (default `50`)
is reached.

## API

| Function | Description |
|---|---|
| `nearest_neighbours(source, target)` | Index of the nearest target point per source point |
| `best_rigid_transform(source, target)` | Kabsch/SVD rigid transform between matched pairs → `(R, t)` |
| `apply_transform(points, R, t)` | `(R @ points.T).T + t` |
| `rms_error(source, target)` | RMS Euclidean distance between matched pairs |
| `icp(source, target, max_iterations=50, tolerance=1e-6, initial_R=None, initial_t=None)` | Full loop → `(R, t, history)`; `history` is the list of RMS errors per iteration, so `history[-1]` is the final RMS error |
| `synthetic_clouds(n_points=200, seed=0)` | Random 3D cloud + transformed noisy copy with known ground truth → `(source, target, R_true, t_true)` |

All functions validate their inputs and raise `ValueError` on empty
clouds, mismatched dimensions/shapes, or too few points for the Kabsch
step (fewer than `D` points in `D` dimensions).

## Run

From anywhere (the demo bootstraps `sys.path` to the repo root):

```bash
python icp_registration/demo.py
```

Run the tests from the repo root:

```bash
pytest tests/test_icp_registration.py -v
```

## Example output

```
ICP point-cloud registration (synthetic clouds, 200 points)
initial RMS error: 0.510926
final RMS error:   0.016360  (history[-1]: 0.016360)
iterations:        11
rotation error:    0.0303 degrees
translation error: 0.002730
true translation:  [ 0.3375 -0.1413 -0.7265]
found translation: [ 0.3375 -0.1402 -0.729 ]
```

(Exact numbers vary with the random seed; the demo uses `seed=0`.)
The final RMS is close to the 0.01 noise level added to the target, and
the recovered rotation/translation are within a fraction of a degree /
a few millimetres of the ground truth.
