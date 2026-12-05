"""Demo: fundamental matrix estimation with RANSAC.

Generates synthetic correspondences (60 inliers + 20 outliers) from a
known random rank-2 fundamental matrix, recovers F with RANSAC, and
prints the inlier count, the mean Sampson error on the inliers, and
how close the recovered F is to the true one (Frobenius distance after
aligning sign and scale -- F is only defined up to scale and sign).
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from fundamental_matrix.matrix import (
    estimate_fundamental_matrix_ransac,
    sampson_distance,
    synthetic_correspondences,
)


def main():
    pts1, pts2, F_true, true_inliers = synthetic_correspondences(
        n_inliers=60, n_outliers=20, seed=0
    )
    F, inlier_mask = estimate_fundamental_matrix_ransac(
        pts1, pts2, threshold=1e-3, max_iters=1000, seed=0
    )

    n_inliers = int(inlier_mask.sum())
    n_true = int(true_inliers.sum())
    correctly_found = int((inlier_mask & true_inliers).sum())
    sampson = sampson_distance(F, pts1, pts2)
    mean_sampson_inliers = float(sampson[inlier_mask].mean()) if n_inliers else float("nan")

    # F is defined up to scale/sign: align both to unit Frobenius norm
    # and flip the sign of the estimate if it points the other way.
    F_aligned = F / np.linalg.norm(F)
    F_true_aligned = F_true / np.linalg.norm(F_true)
    if np.sum(F_aligned * F_true_aligned) < 0:
        F_aligned = -F_aligned
    f_distance = float(np.linalg.norm(F_aligned - F_true_aligned))

    print("Fundamental matrix estimation (RANSAC) demo")
    print(f"Correspondences: {len(pts1)} "
          f"({n_true} true inliers, {len(pts1) - n_true} outliers)")
    print(f"Inliers found by RANSAC: {n_inliers}")
    print(f"True inliers recovered: {correctly_found} / {n_true}")
    print(f"Mean Sampson error on RANSAC inliers: {mean_sampson_inliers:.3e}")
    print(f"Frobenius distance to true F (sign/scale aligned): {f_distance:.3e}")
    print(f"Rank of estimated F: "
          f"{np.linalg.matrix_rank(F, tol=1e-10)} "
          f"(smallest singular value: "
          f"{np.linalg.svd(F, compute_uv=False)[2]:.3e})")
    print(f"Frobenius norm of estimated F: {np.linalg.norm(F):.6f}")


if __name__ == "__main__":
    main()
