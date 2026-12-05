"""Tests for fundamental_matrix."""

import numpy as np
import pytest

from fundamental_matrix.matrix import (
    epipolar_error,
    estimate_fundamental_matrix,
    estimate_fundamental_matrix_ransac,
    normalize_points,
    sampson_distance,
    synthetic_correspondences,
)


def test_eight_point_on_noise_free_inliers_gives_tiny_epipolar_error():
    pts1, pts2, _, mask = synthetic_correspondences(
        n_inliers=60, n_outliers=0, seed=1
    )
    F = estimate_fundamental_matrix(pts1, pts2)
    err = epipolar_error(F, pts1, pts2)
    assert np.max(err) < 1e-6


def test_estimated_fundamental_matrix_has_rank_2():
    pts1, pts2, _, _ = synthetic_correspondences(
        n_inliers=40, n_outliers=0, seed=2
    )
    F = estimate_fundamental_matrix(pts1, pts2)
    assert F.shape == (3, 3)
    assert np.linalg.matrix_rank(F) == 2
    s = np.linalg.svd(F, compute_uv=False)
    assert s[2] < 1e-10


def test_estimated_fundamental_matrix_has_unit_frobenius_norm():
    pts1, pts2, _, _ = synthetic_correspondences(
        n_inliers=40, n_outliers=0, seed=3
    )
    F = estimate_fundamental_matrix(pts1, pts2)
    assert np.linalg.norm(F) == pytest.approx(1.0, abs=1e-12)


def test_ransac_recovers_most_inliers_with_outliers_present():
    pts1, pts2, _, true_mask = synthetic_correspondences(
        n_inliers=60, n_outliers=20, seed=0
    )
    F, inlier_mask = estimate_fundamental_matrix_ransac(
        pts1, pts2, threshold=1e-3, max_iters=1000, seed=0
    )
    assert F.shape == (3, 3)
    assert inlier_mask.dtype == bool
    assert inlier_mask.shape == (80,)
    recovered = int((inlier_mask & true_mask).sum())
    assert recovered >= 54  # at least 90% of the 60 true inliers
    assert int(inlier_mask.sum()) <= 62  # almost no outliers accepted


def test_sampson_distance_of_perfect_correspondences_is_near_zero():
    pts1, pts2, F_true, _ = synthetic_correspondences(
        n_inliers=30, n_outliers=0, seed=4
    )
    dist = sampson_distance(F_true, pts1, pts2)
    assert dist.shape == (30,)
    assert np.all(dist >= 0)
    assert np.max(dist) < 1e-9


def test_epipolar_error_of_perfect_correspondences_is_near_zero():
    pts1, pts2, F_true, _ = synthetic_correspondences(
        n_inliers=30, n_outliers=0, seed=5
    )
    err = epipolar_error(F_true, pts1, pts2)
    assert np.max(err) < 1e-9


def test_too_few_points_raises_value_error():
    rng = np.random.default_rng(0)
    pts1 = rng.uniform(0, 100, size=(7, 2))
    pts2 = rng.uniform(0, 100, size=(7, 2))
    with pytest.raises(ValueError, match="at least 8"):
        estimate_fundamental_matrix(pts1, pts2)
    with pytest.raises(ValueError, match="at least 8"):
        estimate_fundamental_matrix_ransac(pts1, pts2)


def test_mismatched_shapes_raise_value_error():
    rng = np.random.default_rng(0)
    pts1 = rng.uniform(0, 100, size=(10, 2))
    pts2 = rng.uniform(0, 100, size=(9, 2))
    with pytest.raises(ValueError, match="same shape"):
        estimate_fundamental_matrix(pts1, pts2)
    pts_bad = rng.uniform(0, 100, size=(10, 3))
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        estimate_fundamental_matrix(pts1, pts_bad)


def test_normalize_points_centers_centroid_at_origin():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 100, size=(50, 2))
    pts_norm, T = normalize_points(pts)
    assert T.shape == (3, 3)
    assert np.allclose(pts_norm.mean(axis=0), 0.0, atol=1e-12)
    mean_dist = np.mean(np.sqrt(np.sum(pts_norm ** 2, axis=1)))
    assert mean_dist == pytest.approx(np.sqrt(2.0), abs=1e-12)
    # T really maps the original points to the normalized ones.
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    mapped = (T @ pts_h.T).T[:, :2]
    assert np.allclose(mapped, pts_norm, atol=1e-12)


def test_ransac_refit_is_close_to_true_f():
    pts1, pts2, F_true, _ = synthetic_correspondences(
        n_inliers=60, n_outliers=20, seed=0
    )
    F, _ = estimate_fundamental_matrix_ransac(
        pts1, pts2, threshold=1e-3, max_iters=1000, seed=0
    )
    F = F / np.linalg.norm(F)
    F_true = F_true / np.linalg.norm(F_true)
    if np.sum(F * F_true) < 0:
        F = -F
    assert np.linalg.norm(F - F_true) < 1e-3
