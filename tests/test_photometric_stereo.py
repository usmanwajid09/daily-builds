"""Tests for photometric_stereo."""

import numpy as np
import pytest

from photometric_stereo.stereo import (
    mean_angular_error,
    photometric_stereo,
    render_normal_map,
    synthetic_sphere_images,
)

LIGHTS = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0],
    ],
    dtype=float,
)


def sphere_mask(size):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = size / 2.0 - 1.0
    return ((xx - c) ** 2 + (yy - c) ** 2) <= r ** 2


def recoverable_mask(size, lights):
    """Sphere pixels lit by >= 3 lights (the only ones solvable)."""
    _, true_normals, _ = synthetic_sphere_images(size=size, light_dirs=lights)
    dots = np.einsum("hwc,nc->nhw", true_normals, lights)
    return sphere_mask(size) & ((dots > 0).sum(axis=0) >= 3)


def test_sphere_recovery_accuracy():
    images, true_normals, _ = synthetic_sphere_images(
        size=64, light_dirs=LIGHTS
    )
    normals, _ = photometric_stereo(images, LIGHTS)
    mae = mean_angular_error(normals, true_normals, mask=recoverable_mask(64, LIGHTS))
    assert mae < 5.0


def test_albedo_recovery():
    images, _, true_albedo = synthetic_sphere_images(
        size=64, light_dirs=LIGHTS, albedo_value=0.8
    )
    _, albedo = photometric_stereo(images, LIGHTS)
    mask = recoverable_mask(64, LIGHTS)
    assert np.allclose(albedo[mask], true_albedo[mask], atol=1e-6)
    assert np.allclose(albedo[mask], 0.8, atol=1e-6)


def test_too_few_images_raises():
    images, _, _ = synthetic_sphere_images(size=16, light_dirs=LIGHTS)
    with pytest.raises(ValueError, match="at least 3"):
        photometric_stereo(images[:2], LIGHTS[:2])


def test_mismatched_shapes_raises():
    rng = np.random.default_rng(0)
    images = [rng.random((8, 8)), rng.random((9, 8)), rng.random((8, 8))]
    with pytest.raises(ValueError):
        photometric_stereo(images, LIGHTS[:3])


def test_bad_light_dirs_shape_raises():
    images, _, _ = synthetic_sphere_images(size=16, light_dirs=LIGHTS)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        photometric_stereo(images, LIGHTS[:, :2])
    with pytest.raises(ValueError):
        photometric_stereo(images, LIGHTS[:3])  # wrong row count


def test_zero_light_direction_raises():
    images, _, _ = synthetic_sphere_images(size=16, light_dirs=LIGHTS)
    bad = LIGHTS.copy()
    bad[0] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="zero"):
        photometric_stereo(images, bad)


def test_zero_intensity_pixel_no_nan():
    images, _, _ = synthetic_sphere_images(size=32, light_dirs=LIGHTS)
    images[:, 0, 0] = 0.0  # fully black pixel
    normals, albedo = photometric_stereo(images, LIGHTS)
    assert np.all(np.isfinite(normals))
    assert np.all(np.isfinite(albedo))
    assert albedo[0, 0] == pytest.approx(0.0)
    assert normals[0, 0].tolist() == [0.0, 0.0, 1.0]


def test_normals_are_unit_length():
    images, _, _ = synthetic_sphere_images(size=32, light_dirs=LIGHTS)
    normals, _ = photometric_stereo(images, LIGHTS)
    lengths = np.linalg.norm(normals, axis=2)
    assert np.allclose(lengths, 1.0, atol=1e-9)


def test_mean_angular_error_identical_is_zero():
    _, true_normals, _ = synthetic_sphere_images(
        size=32, light_dirs=LIGHTS
    )
    assert mean_angular_error(true_normals, true_normals) == pytest.approx(0.0, abs=1e-6)


def test_mean_angular_error_known_angle():
    n1 = np.zeros((2, 2, 3))
    n1[..., 2] = 1.0
    n2 = np.zeros((2, 2, 3))
    n2[..., 1] = 1.0
    assert mean_angular_error(n1, n2) == pytest.approx(90.0)


def test_render_normal_map():
    normals = np.zeros((2, 2, 3))
    normals[..., 2] = 1.0  # (0, 0, 1) -> (127/128, 127/128, 255)
    rgb = render_normal_map(normals)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 0, 2] == 255
    assert rgb[0, 0, 0] in (127, 128)


def test_three_lights_suffice():
    images, true_normals, _ = synthetic_sphere_images(
        size=32, light_dirs=LIGHTS[:3]
    )
    normals, _ = photometric_stereo(images, LIGHTS[:3])
    mae = mean_angular_error(normals, true_normals, mask=recoverable_mask(32, LIGHTS[:3]))
    assert mae < 5.0


def test_non_unit_light_dirs_accepted():
    images, true_normals, _ = synthetic_sphere_images(
        size=32, light_dirs=LIGHTS
    )
    normals, _ = photometric_stereo(images, LIGHTS * 5.0)
    mae = mean_angular_error(normals, true_normals, mask=recoverable_mask(32, LIGHTS))
    assert mae < 5.0
