# camera_calibration_simple

Pinhole camera model: project 3D points with K + R|t, and recover the
camera (intrinsics, rotation, translation) from 3D/2D correspondences
with the Direct Linear Transform.

## What it does

- `project_points(points3d, K, R, t)` — projects (N, 3) world points
  to (N, 2) pixel coordinates: `x ~ K [R | t] X`.
- `calibrate_dlt(points3d, points2d)` — recovers `(K, R, t)` from at
  least 6 correspondences via DLT (SVD) + RQ decomposition of the
  projection matrix. K is normalised to K[2, 2] == 1, R is a proper
  rotation (det +1).
- `reprojection_error(points3d, points2d, K, R, t)` — mean Euclidean
  reprojection error in pixels.
- `rotation_matrix(rx, ry, rz)` — rotation matrix from Euler angles.

## How it works

Each correspondence gives two linear equations in the 12 entries of
the projection matrix P; stacking ≥6 of them and taking the smallest
singular vector (SVD) gives P up to scale. RQ decomposition splits
P into upper-triangular K and rotation R, and t follows from
`K⁻¹ P[:, 3]` (solved before normalising K, so the scale is right).

## Run

```bash
python camera_calibration_simple/demo.py
python -m pytest tests/test_camera_calibration_simple.py -q
```

## Example output

```
Recovered K:
[[800.   0. 320.]
 [  0. 800. 240.]
 [  0.   0.   1.]]
Recovered fx=800.0000 fy=800.0000 cx=320.0000 cy=240.0000
True        fx=800.0000 fy=800.0000 cx=320.0000 cy=240.0000
Recovered t: [ 0.5 -0.3  8. ] (true [ 0.5 -0.3  8. ])
Rotation error (Frobenius): 1.29e-12
Mean reprojection error (noise-free): 2.74e-11 px
With 0.5px Gaussian noise: fx=803.58 (true 800), mean reprojection error=0.504 px
```
