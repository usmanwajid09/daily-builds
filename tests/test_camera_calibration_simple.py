"""Tests for camera_calibration_simple."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera_calibration_simple.calibration import (
    project_points, calibrate_dlt, reprojection_error, rotation_matrix)
from camera_calibration_simple.demo import make_points, K_TRUE, R_TRUE, T_TRUE


def test_project_points_known_case():
    K = np.eye(3)
    R = np.eye(3)
    t = np.zeros(3)
    pts = np.array([[2.0, 4.0, 2.0], [-1.0, 1.0, 1.0]])
    out = project_points(pts, K, R, t)
    assert np.allclose(out, [[1.0, 2.0], [-1.0, 1.0]])


def test_rotation_matrix_is_rotation():
    R = rotation_matrix(0.3, -0.5, 0.2)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(R) - 1.0) < 1e-12


def test_dlt_recovers_intrinsics_noise_free():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    K, R, t = calibrate_dlt(pts3, pts2)
    assert abs(K[0, 0] - 800.0) < 1e-6
    assert abs(K[1, 1] - 800.0) < 1e-6
    assert abs(K[0, 2] - 320.0) < 1e-6
    assert abs(K[1, 2] - 240.0) < 1e-6
    assert abs(K[0, 1]) < 1e-6
    assert K[2, 2] == pytest.approx(1.0)


def test_dlt_recovers_rotation_and_translation():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    _, R, t = calibrate_dlt(pts3, pts2)
    assert np.linalg.norm(R - R_TRUE) < 1e-6
    assert np.allclose(t, T_TRUE, atol=1e-6)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9


def test_reprojection_error_noise_free_tiny():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    K, R, t = calibrate_dlt(pts3, pts2)
    assert reprojection_error(pts3, pts2, K, R, t) < 1e-6


def test_dlt_with_noise_small_error():
    rng = np.random.default_rng(11)
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    noisy = pts2 + rng.normal(0, 0.5, size=pts2.shape)
    K, R, t = calibrate_dlt(pts3, noisy)
    assert reprojection_error(pts3, noisy, K, R, t) < 1.0
    assert abs(K[0, 0] - 800.0) < 10.0


def test_reprojection_error_of_true_camera_is_zero():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    assert reprojection_error(pts3, pts2, K_TRUE, R_TRUE, T_TRUE) < 1e-9


def test_validation_errors():
    pts3 = make_points()
    pts2 = project_points(pts3, K_TRUE, R_TRUE, T_TRUE)
    with pytest.raises(ValueError):
        calibrate_dlt(pts3[:5], pts2[:5])  # too few points
    with pytest.raises(ValueError):
        calibrate_dlt(pts3, pts2[:10])     # mismatched counts
    with pytest.raises(ValueError):
        project_points(np.zeros((6, 2)), K_TRUE, R_TRUE, T_TRUE)
    with pytest.raises(ValueError):
        project_points(pts3, np.eye(2), R_TRUE, T_TRUE)
    with pytest.raises(ValueError):
        # Points behind the camera (identity pose, negative Z).
        project_points(np.array([[0.0, 0.0, -5.0]] * 6),
                       np.eye(3), np.eye(3), np.zeros(3))
