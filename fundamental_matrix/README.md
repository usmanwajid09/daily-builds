# Fundamental Matrix Estimation

Estimates the fundamental matrix **F** (3×3, rank 2) relating point
correspondences between two views of the same scene, from scratch
with **numpy only** — no OpenCV, no scipy, no matplotlib.

For a point `x1` in image 1 and its match `x2` in image 2 (homogeneous
coordinates), the epipolar constraint is:

```
x2^T F x1 = 0
```

## How it works

- **Normalized 8-point algorithm** (`estimate_fundamental_matrix`):
  builds the linear system `A f = 0` from the constraint above and
  solves it by SVD (the solution is the smallest right-singular
  vector of `A`).
- **Hartley normalization** (`normalize_points`): before solving, each
  point set is translated so its centroid is at the origin and scaled
  so the mean distance from the origin is √2. This makes the SVD
  well-conditioned; the result is denormalized afterwards
  (`F = T2^T F_norm T1`).
- **Rank-2 enforcement**: a true fundamental matrix has rank 2, so
  the smallest singular value of the estimated F is set to zero
  before denormalization. The result is scaled to unit Frobenius norm.
- **RANSAC + Sampson error** (`estimate_fundamental_matrix_ransac`):
  repeatedly fits F to a random 8-point sample, scores every
  correspondence by its **Sampson distance** — the algebraic error
  divided by the epipolar-line gradient magnitude, a first-order
  approximation of the geometric distance to the epipolar line —
  keeps the model with the most inliers, then refits on all inliers.
- `synthetic_correspondences` generates test data: a random rank-2 F,
  exact inliers lying on their epipolar lines, plus random outliers.
- `epipolar_error` returns the algebraic error `|x2^T F x1|` per
  correspondence.

## Files

| File | Contents |
| --- | --- |
| `matrix.py` | All public functions |
| `demo.py` | Standalone demo (synthetic data + RANSAC) |
| `__init__.py` | Public exports |

## How to run

Demo (works from any directory):

```bash
python fundamental_matrix/demo.py
```

Tests (from the repo root):

```bash
python -m pytest tests/test_fundamental_matrix.py -v
```

## Example output

```
Fundamental matrix estimation (RANSAC) demo
Correspondences: 80 (60 true inliers, 20 outliers)
Inliers found by RANSAC: 60
True inliers recovered: 60 / 60
Mean Sampson error on RANSAC inliers: 8.979e-15
Frobenius distance to true F (sign/scale aligned): 1.460e-14
Rank of estimated F: 2 (smallest singular value: 1.107e-15)
Frobenius norm of estimated F: 1.000000
```

(The smallest-singular-value figure varies slightly with floating-point
rounding; the key numbers are the 60/60 inliers and the ~1e-14 errors.)
