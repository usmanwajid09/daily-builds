"""Demo: Perspective-n-Point pose estimation on a synthetic scene.

Generates a random noise-free scene (30 3D points, known intrinsics
and true pose), recovers the pose with the DLT estimator, and prints
the rotation error, translation error and mean reprojection error.
For noise-free data all three should be (numerically) zero.
"""

import os
import sys

import numpy as np

# Allow running as `python pnp_pose_estimation/demo.py` from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_pose_estimation.pose import (
    estimate_pose_pnp,
    mean_reprojection_error,
    rotation_error_degrees,
    synthetic_pnp_scene,
)


def main():
    points_3d, points_2d, K, R_true, t_true = synthetic_pnp_scene(
        n_points=30, seed=0
    )
    R_est, t_est = estimate_pose_pnp(points_3d, points_2d, K)

    rot_err = rotation_error_degrees(R_est, R_true)
    trans_err = float(np.linalg.norm(t_est - t_true))
    mean_reproj = mean_reprojection_error(
        points_3d, points_2d, K, R_est, t_est
    )

    print("PnP pose estimation (synthetic scene, 30 points, noise-free)")
    print(f"  Rotation error:        {rot_err:.6f} degrees")
    print(f"  Translation error:     {trans_err:.6e}")
    print(f"  Mean reprojection err: {mean_reproj:.6e} px")
    print()
    print("True rotation R:")
    print(np.array2string(R_true, precision=4, suppress_small=True))
    print("Estimated rotation R:")
    print(np.array2string(R_est, precision=4, suppress_small=True))
    print(f"True translation t:      {t_true}")
    print(f"Estimated translation t: {t_est}")


if __name__ == "__main__":
    main()
