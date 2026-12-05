import numpy as np
import pytest

from pnp_pose_estimation.pose import (
    estimate_pose_pnp,
    mean_reprojection_error,
    project_points,
    reprojection_error,
    rotation_error_degrees,
    synthetic_pnp_scene,
)


def test_noise_free_recovery():
    """Noise-free scene: pose recovered to numerical precision."""
    pts3d, pts2d, K, R_true, t_true = synthetic_pnp_scene(n_points=30, seed=0)
    R_est, t_est = estimate_pose_pnp(pts3d, pts2d, K)
    assert rotation_error_degrees(R_est, R_true) < 1.0
    assert np.linalg.norm(t_est - t_true) < 1e-6
    assert mean_reprojection_error(pts3d, pts2d, K, R_est, t_est) < 1e-6


def test_estimated_rotation_is_valid():
    """Estimated R is orthonormal with determinant +1."""
    pts3d, pts2d, K, _, _ = synthetic_pnp_scene(n_points=30, seed=1)
    R_est, _ = estimate_pose_pnp(pts3d, pts2d, K)
    assert np.allclose(R_est @ R_est.T, np.eye(3), atol=1e-9)
    assert np.allclose(R_est.T @ R_est, np.eye(3), atol=1e-9)
    assert np.linalg.det(R_est) == pytest.approx(1.0, abs=1e-9)


def test_too_few_points_raises():
    pts3d, pts2d, K, _, _ = synthetic_pnp_scene(n_points=30, seed=0)
    with pytest.raises(ValueError, match="at least 6"):
        estimate_pose_pnp(pts3d[:5], pts2d[:5], K)


def test_mismatched_shapes_raises():
    pts3d, pts2d, K, _, _ = synthetic_pnp_scene(n_points=30, seed=0)
    with pytest.raises(ValueError, match="same number of rows"):
        estimate_pose_pnp(pts3d, pts2d[:10], K)
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        estimate_pose_pnp(pts3d, pts3d, K)


def test_singular_K_raises():
    pts3d, pts2d, _, _, _ = synthetic_pnp_scene(n_points=30, seed=0)
    K_singular = np.zeros((3, 3))
    with pytest.raises(ValueError, match="invertible"):
        estimate_pose_pnp(pts3d, pts2d, K_singular)


def test_points_behind_camera_raise():
    K = np.array([[800.0, 0.0, 320.0],
                  [0.0, 800.0, 240.0],
                  [0.0, 0.0, 1.0]])
    R = np.eye(3)
    t = np.zeros(3)
    pts_behind = np.array([[0.0, 0.0, -1.0], [0.5, 0.5, 1.0]])
    with pytest.raises(ValueError, match="in front of the camera"):
        project_points(pts_behind, K, R, t)


def test_reprojection_error_of_true_pose_is_zero():
    pts3d, pts2d, K, R_true, t_true = synthetic_pnp_scene(n_points=30, seed=2)
    errors = reprojection_error(pts3d, pts2d, K, R_true, t_true)
    assert errors.shape == (30,)
    assert np.all(errors < 1e-9)
    assert mean_reprojection_error(pts3d, pts2d, K, R_true, t_true) < 1e-9


def test_rotation_error_degrees_identical_is_zero():
    _, _, _, R_true, _ = synthetic_pnp_scene(n_points=10, seed=3)
    assert rotation_error_degrees(R_true, R_true) == pytest.approx(0.0, abs=1e-4)


def test_rotation_error_degrees_known_angle():
    # 90-degree rotation about the z-axis.
    Rz90 = np.array([[0.0, -1.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0]])
    assert rotation_error_degrees(Rz90, np.eye(3)) == pytest.approx(90.0, abs=1e-9)


def test_small_noise_still_gives_small_errors():
    """Seeded 0.5 px Gaussian noise: rotation < 1 deg, reproj < 1 px."""
    pts3d, pts2d, K, R_true, t_true = synthetic_pnp_scene(n_points=40, seed=4)
    rng = np.random.default_rng(123)
    noisy_2d = pts2d + rng.normal(0.0, 0.5, size=pts2d.shape)
    R_est, t_est = estimate_pose_pnp(pts3d, noisy_2d, K)
    assert rotation_error_degrees(R_est, R_true) < 1.0
    assert np.linalg.norm(t_est - t_true) < 0.05
    assert mean_reprojection_error(pts3d, noisy_2d, K, R_est, t_est) < 1.0


def test_project_points_known_case():
    """Point on the optical axis at depth 2 projects to the principal point."""
    K = np.array([[800.0, 0.0, 320.0],
                  [0.0, 800.0, 240.0],
                  [0.0, 0.0, 1.0]])
    projected = project_points(np.array([[0.0, 0.0, 2.0]]), K, np.eye(3), np.zeros(3))
    assert projected.shape == (1, 2)
    assert np.allclose(projected[0], [320.0, 240.0])
