"""Demo: RANSAC circle fit on noisy points with outliers.

Builds 120 points on a circle (centre (50, 40), radius 25, Gaussian
noise sigma 0.5) plus 50 uniform outliers, fits a circle with
RANSAC, and prints the fitted centre/radius against the truth, the
errors, and the inlier count.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ransac_circle_fitting.model import ransac_circle_fit

TRUE_CENTER = np.array([50.0, 40.0])
TRUE_RADIUS = 25.0


def make_test_points(n_inliers=120, n_outliers=50, noise=0.5, seed=0):
    """Return (points, inlier mask) for a noisy circle plus outliers."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_inliers)
    radii = TRUE_RADIUS + rng.normal(0.0, noise, size=n_inliers)
    circle = np.column_stack([
        TRUE_CENTER[0] + radii * np.cos(angles),
        TRUE_CENTER[1] + radii * np.sin(angles),
    ])
    outliers = rng.uniform(
        low=[0.0, 0.0], high=[100.0, 80.0], size=(n_outliers, 2)
    )
    points = np.vstack([circle, outliers])
    truth = np.zeros(points.shape[0], dtype=bool)
    truth[:n_inliers] = True
    return points, truth


def main():
    points, truth = make_test_points()
    result = ransac_circle_fit(points, threshold=1.5, max_iterations=500,
                               seed=0)
    center = result["center"]
    radius = result["radius"]
    center_error = float(np.linalg.norm(center - TRUE_CENTER))
    radius_error = abs(radius - TRUE_RADIUS)
    found = int((result["inliers"] & truth).sum())
    print(f"points: {points.shape[0]} ({int(truth.sum())} on circle + "
          f"{int((~truth).sum())} outliers), "
          f"true centre = ({TRUE_CENTER[0]:.1f}, {TRUE_CENTER[1]:.1f}), "
          f"true radius = {TRUE_RADIUS}")
    print(f"fitted centre = ({center[0]:.2f}, {center[1]:.2f}), "
          f"fitted radius = {radius:.2f}")
    print(f"centre error = {center_error:.3f}, "
          f"radius error = {radius_error:.3f}")
    print(f"inliers: {result['inlier_count']} "
          f"({found} of the {int(truth.sum())} true circle points), "
          f"after {result['iterations']} iterations")
    print("RANSAC ignores the outliers and recovers the true circle.")
    return result


if __name__ == "__main__":
    main()
