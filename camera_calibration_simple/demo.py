"""Demo: recover known camera intrinsics from synthetic correspondences."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera_calibration_simple.calibration import (
    project_points, calibrate_dlt, reprojection_error, rotation_matrix)

K_TRUE = np.array([[800.0, 0.0, 320.0],
                   [0.0, 800.0, 240.0],
                   [0.0, 0.0, 1.0]])
R_TRUE = rotation_matrix(0.15, -0.25, 0.05)
T_TRUE = np.array([0.5, -0.3, 8.0])


def make_points(n=24, seed=3):
    rng = np.random.default_rng(seed)
    pts3 = rng.uniform(-2, 2, size=(n, 3))
    pts3[:, 2] = rng.uniform(0.5, 2.5, size=n)
    return pts3


def main():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    print("True K:\n%s" % K_TRUE)
    K, R, t = calibrate_dlt(pts3, pts2)
    print("Recovered K:\n%s" % np.round(K, 6))
    print("Recovered fx=%.4f fy=%.4f cx=%.4f cy=%.4f"
          % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("True        fx=800.0000 fy=800.0000 cx=320.0000 cy=240.0000")
    print("Recovered t: %s (true %s)" % (np.round(t, 6), T_TRUE))
    print("Rotation error (Frobenius): %.2e" % np.linalg.norm(R - R_TRUE))
    err = reprojection_error(pts3, pts2, K, R, t)
    print("Mean reprojection error (noise-free): %.2e px" % err)

    rng = np.random.default_rng(11)
    noisy2 = pts2 + rng.normal(0, 0.5, size=pts2.shape)
    Kn, Rn, tn = calibrate_dlt(pts3, noisy2)
    err_n = reprojection_error(pts3, noisy2, Kn, Rn, tn)
    print("With 0.5px Gaussian noise: fx=%.2f (true 800), "
          "mean reprojection error=%.3f px" % (Kn[0, 0], err_n))


if __name__ == "__main__":
    main()
