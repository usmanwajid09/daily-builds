# PnP Pose Estimation

Perspective-n-Point (PnP) pose estimation from scratch — **numpy + stdlib only**
(no OpenCV, no scipy, no matplotlib).

## What it does

Given 2D–3D point correspondences and known camera intrinsics `K`, it recovers
the camera pose — rotation `R` (3×3) and translation `t` (3,) — that maps world
points into the camera frame:

```
x_pixel ~ K [R | t] X_world
```

## How it works

1. **Normalize** the 2D points with `K⁻¹`, so the linear system directly
   estimates `[R | t]` instead of the full projection matrix.
2. **DLT (Direct Linear Transform):** each correspondence contributes two
   linear equations from the cross-product constraint `x × [R|t] X = 0`,
   giving a `2N × 12` homogeneous system `A p = 0`.
3. **SVD:** the solution is the right-singular vector of `A` belonging to
   the smallest singular value (the last row of `Vᵀ`).
4. **Rotation orthonormalization:** the estimated 3×3 block is rescaled
   (mean column norm) and projected onto SO(3) with another SVD —
   `R = U Vᵀ`, flipping a column of `U` if `det(R) = -1` so `det(R) = +1`.
   The translation is rescaled by the same factor, and the overall sign
   is chosen so the points end up in front of the camera.

Helpers: `project_points` (3D → pixels, rejects points behind the camera),
`reprojection_error` / `mean_reprojection_error` (pixel errors),
`rotation_error_degrees` (angle of `R_trueᵀ R_est`), and
`synthetic_pnp_scene` (random intrinsics, pose and in-front points).

## How to run

From the repo root:

```bash
python pnp_pose_estimation/demo.py
```

Or from anywhere (the demo bootstraps `sys.path` to the repo root):

```bash
cd /tmp && python ~/workspace/daily-builds/pnp_pose_estimation/demo.py
```

Run the tests from the repo root:

```bash
pytest tests/test_pnp_pose_estimation.py -v
```

## Example output

```
PnP pose estimation (synthetic scene, 30 points, noise-free)
  Rotation error:        0.000000 degrees
  Translation error:     1.2e-15
  Mean reprojection err: 1.4e-13 px
```

For noise-free synthetic data the recovered pose matches the true pose to
numerical precision. With small pixel noise (σ = 0.5 px) the rotation error
stays well under 1° and the mean reprojection error under ~1 px.
