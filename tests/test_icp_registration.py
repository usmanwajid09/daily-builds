"""Tests for icp_registration."""

import numpy as np
import pytest

from icp_registration.icp import (
    apply_transform,
    best_rigid_transform,
    icp,
    nearest_neighbours,
    rms_error,
    synthetic_clouds,
)


def _random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_best_rigid_transform_recovers_known_transform():
    rng = np.random.default_rng(42)
    source = rng.normal(size=(50, 3))
    R_true = _random_rotation(rng)
    t_true = rng.uniform(-1, 1, size=3)
    target = apply_transform(source, R_true, t_true)
    R, t = best_rigid_transform(source, target)
    assert np.allclose(R, R_true, atol=1e-10)
    assert np.allclose(t, t_true, atol=1e-10)


def test_apply_transform_matches_manual_computation():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(10, 3))
    R = _random_rotation(rng)
    t = rng.uniform(-1, 1, size=3)
    expected = (R @ points.T).T + t
    assert np.allclose(apply_transform(points, R, t), expected)


def test_nearest_neighbours_finds_true_nearest():
    source = np.array([[0.0, 0.0], [5.0, 5.0], [2.1, 0.0]])
    target = np.array([[0.1, 0.0], [2.0, 0.0], [4.9, 5.1], [10.0, 10.0]])
    assert list(nearest_neighbours(source, target)) == [0, 2, 1]


def test_icp_converges_to_small_final_rms():
    source, target, _R, _t = synthetic_clouds(n_points=200, seed=0)
    R, t, history = icp(source, target)
    assert len(history) >= 1
    assert history[-1] < 0.05  # noise sigma is 0.01, so ~0.017 expected
    assert history[-1] < history[0]


def test_icp_rotation_and_translation_close_to_truth():
    source, target, R_true, t_true = synthetic_clouds(n_points=200, seed=0)
    R, t, _history = icp(source, target)
    cos_angle = (np.trace(R @ R_true.T) - 1.0) / 2.0
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    assert angle_deg < 1.0
    assert np.linalg.norm(t - t_true) < 0.05


def test_identity_case_source_equals_target():
    source, _target, _R, _t = synthetic_clouds(n_points=100, seed=3)
    R, t, history = icp(source, source.copy())
    assert np.allclose(R, np.eye(3), atol=1e-8)
    assert np.allclose(t, np.zeros(3), atol=1e-8)
    assert history[-1] < 1e-8


def test_mismatched_dimensions_raise_value_error():
    with pytest.raises(ValueError):
        nearest_neighbours(np.zeros((5, 2)), np.zeros((5, 3)))
    with pytest.raises(ValueError):
        best_rigid_transform(np.zeros((5, 2)), np.zeros((5, 3)))
    with pytest.raises(ValueError):
        icp(np.zeros((5, 2)), np.zeros((5, 3)))


def test_empty_cloud_raises_value_error():
    with pytest.raises(ValueError):
        nearest_neighbours(np.empty((0, 3)), np.zeros((5, 3)))
    with pytest.raises(ValueError):
        best_rigid_transform(np.empty((0, 3)), np.empty((0, 3)))
    with pytest.raises(ValueError):
        rms_error(np.empty((0, 3)), np.empty((0, 3)))
    with pytest.raises(ValueError):
        icp(np.empty((0, 3)), np.zeros((5, 3)))


def test_rms_error_of_identical_clouds_is_zero():
    rng = np.random.default_rng(7)
    points = rng.normal(size=(20, 3))
    assert rms_error(points, points) == 0.0


def test_synthetic_clouds_have_known_ground_truth():
    source, target, R_true, t_true = synthetic_clouds(n_points=50, seed=5)
    assert source.shape == (50, 3)
    assert target.shape == (50, 3)
    assert np.allclose(np.linalg.det(R_true), 1.0, atol=1e-10)
    aligned = apply_transform(source, R_true, t_true)
    assert rms_error(aligned, target) < 0.05
