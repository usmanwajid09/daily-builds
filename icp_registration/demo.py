"""Demo: ICP point-cloud registration on synthetic clouds.

Generates a random 3D source cloud, transforms it with a known
rotation + translation (plus a little noise) to make the target, then
runs ICP from the identity transform and prints the initial RMS error,
the final RMS error, the number of iterations, and the rotation /
translation error against the known ground truth.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from icp_registration.icp import (
    apply_transform,
    icp,
    nearest_neighbours,
    rms_error,
    synthetic_clouds,
)


def rotation_error_degrees(R_est, R_true):
    """Angle (degrees) of R_est @ R_true.T — 0 means identical rotations."""
    cos_angle = (np.trace(R_est @ R_true.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def main():
    source, target, R_true, t_true = synthetic_clouds(n_points=200, seed=0)

    initial_indices = nearest_neighbours(source, target)
    initial_rms = rms_error(source, target[initial_indices])

    R, t, history = icp(source, target, max_iterations=50, tolerance=1e-6)

    aligned = apply_transform(source, R, t)
    final_indices = nearest_neighbours(aligned, target)
    final_rms = rms_error(aligned, target[final_indices])

    print("ICP point-cloud registration (synthetic clouds, 200 points)")
    print(f"initial RMS error: {initial_rms:.6f}")
    print(f"final RMS error:   {final_rms:.6f}  (history[-1]: {history[-1]:.6f})")
    print(f"iterations:        {len(history)}")
    print(f"rotation error:    {rotation_error_degrees(R, R_true):.4f} degrees")
    print(f"translation error: {np.linalg.norm(t - t_true):.6f}")
    print(f"true translation:  {np.round(t_true, 4)}")
    print(f"found translation: {np.round(t, 4)}")


if __name__ == "__main__":
    main()
