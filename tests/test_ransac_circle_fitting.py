"""Tests for ransac_circle_fitting."""

import numpy as np
import pytest

from ransac_circle_fitting.model import (
    circle_residuals,
    fit_circle_from_3_points,
    fit_circle_least_squares,
    ransac_circle_fit,
)
from ransac_circle_fitting.demo import (
    TRUE_CENTER,
    TRUE_RADIUS,
    make_test_points,
)


def test_recovers_circle_with_outliers():
    points, truth = make_test_points()
    result = ransac_circle_fit(points, threshold=1.5, seed=0)
    assert np.linalg.norm(result["center"] - TRUE_CENTER) < 0.5
    assert abs(result["radius"] - TRUE_RADIUS) < 0.5
    assert result["inlier_count"] >= 110
    # Almost all inliers are true circle points, not outliers.
    assert int((result["inliers"] & truth).sum()) >= 110


def test_perfect_circle_recovered_exactly():
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    points = np.column_stack([
        10.0 + 5.0 * np.cos(angles),
        20.0 + 5.0 * np.sin(angles),
    ])
    result = ransac_circle_fit(points, threshold=0.1, seed=0)
    assert np.allclose(result["center"], [10.0, 20.0], atol=1e-6)
    assert result["radius"] == pytest.approx(5.0, abs=1e-6)
    assert result["inlier_count"] == 40


def test_result_dict_shape():
    points, _ = make_test_points()
    result = ransac_circle_fit(points, threshold=1.5, seed=0)
    assert result["inliers"].shape == (points.shape[0],)
    assert result["inliers"].dtype == bool
    assert isinstance(result["inlier_count"], int)
    assert isinstance(result["iterations"], int)
    assert result["iterations"] <= 500


def test_deterministic_with_seed():
    points, _ = make_test_points()
    first = ransac_circle_fit(points, threshold=1.5, seed=7)
    second = ransac_circle_fit(points, threshold=1.5, seed=7)
    assert np.array_equal(first["center"], second["center"])
    assert first["radius"] == second["radius"]
    assert np.array_equal(first["inliers"], second["inliers"])


def test_three_point_fit_known_circle():
    fitted = fit_circle_from_3_points(
        np.array([15.0, 20.0]), np.array([10.0, 25.0]), np.array([5.0, 20.0])
    )
    assert fitted is not None
    center, radius = fitted
    assert np.allclose(center, [10.0, 20.0])
    assert radius == pytest.approx(5.0)


def test_three_point_fit_collinear_returns_none():
    fitted = fit_circle_from_3_points(
        np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([2.0, 2.0])
    )
    assert fitted is None


def test_least_squares_fit_known_circle():
    angles = np.linspace(0.0, 2.0 * np.pi, 30, endpoint=False)
    points = np.column_stack([
        3.0 + 7.0 * np.cos(angles),
        -2.0 + 7.0 * np.sin(angles),
    ])
    center, radius = fit_circle_least_squares(points)
    assert np.allclose(center, [3.0, -2.0], atol=1e-9)
    assert radius == pytest.approx(7.0, abs=1e-9)


def test_circle_residuals():
    points = np.array([[15.0, 20.0], [10.0, 25.0], [10.0, 20.0]])
    residuals = circle_residuals(points, np.array([10.0, 20.0]), 5.0)
    assert np.allclose(residuals, [0.0, 0.0, 5.0])


def test_too_few_points_raises():
    with pytest.raises(ValueError, match="at least 3 points"):
        ransac_circle_fit(np.array([[0.0, 0.0], [1.0, 1.0]]))


def test_wrong_shape_raises():
    with pytest.raises(ValueError, match="shape \\(N, 2\\)"):
        ransac_circle_fit(np.zeros((5, 3)))


def test_nonpositive_threshold_raises():
    points, _ = make_test_points()
    with pytest.raises(ValueError, match="threshold"):
        ransac_circle_fit(points, threshold=0.0)


def test_all_collinear_points_raise():
    points = np.column_stack([np.arange(10, dtype=float),
                              np.arange(10, dtype=float)])
    with pytest.raises(RuntimeError, match="no circle"):
        ransac_circle_fit(points, threshold=1.0, max_iterations=20,
                          min_inliers=3)


def test_bad_radius_raises_in_residuals():
    with pytest.raises(ValueError, match="radius"):
        circle_residuals(np.zeros((3, 2)), np.array([0.0, 0.0]), -1.0)
