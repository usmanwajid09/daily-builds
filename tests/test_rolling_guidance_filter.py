"""Tests for rolling_guidance_filter."""

import numpy as np
import pytest

from rolling_guidance_filter import (gaussian_blur,
                                      joint_bilateral_filter,
                                      rolling_guidance_filter)
from rolling_guidance_filter.demo import make_test_image

def test_constant_image_unchanged():
    image = np.full((16, 20), 0.42)
    assert np.allclose(rolling_guidance_filter(image), 0.42, atol=1e-6)


def test_output_shape_dtype_finite():
    out = rolling_guidance_filter(make_test_image())
    assert out.shape == (48, 64)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_noise_reduced_in_flat_regions():
    image = make_test_image()
    out = rolling_guidance_filter(image)
    assert out[:, 2:24].std() < 0.5 * image[:, 2:24].std()
    assert out[:, 40:62].std() < 0.5 * image[:, 40:62].std()


def test_edge_preserved_better_than_noise():
    image = make_test_image()
    out = rolling_guidance_filter(image)
    step = out[:, 40].mean() - out[:, 23].mean()
    assert step > 0.45  # most of the true 0.6 step survives
    assert step > 10 * out[:, 2:24].std()


def test_input_not_mutated():
    image = make_test_image()
    original = image.copy()
    rolling_guidance_filter(image)
    assert np.array_equal(image, original)


def test_list_input_accepted():
    out = rolling_guidance_filter([[0.2] * 8, [0.8] * 8])
    assert out.shape == (2, 8)


def test_rejects_3d_image():
    with pytest.raises(ValueError, match="2-D"):
        rolling_guidance_filter(np.zeros((4, 4, 3)))


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        rolling_guidance_filter(np.zeros((0, 5)))


def test_rejects_non_finite_image():
    image = make_test_image()
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rolling_guidance_filter(image)

def test_rejects_bad_sigma_s():
    with pytest.raises(ValueError, match="sigma_s"):
        rolling_guidance_filter(make_test_image(), sigma_s=0)


def test_rejects_bad_sigma_r_and_iterations():
    with pytest.raises(ValueError, match="sigma_r"):
        rolling_guidance_filter(make_test_image(), sigma_r=0)
    with pytest.raises(ValueError, match="iterations"):
        rolling_guidance_filter(make_test_image(), iterations=0)


def test_small_texture_removed():
    texture = np.full((32, 32), 0.5)
    texture[::2, ::2] += 0.1
    texture[1::2, 1::2] += 0.1
    assert rolling_guidance_filter(texture).std() < 0.2 * texture.std()


def test_gaussian_blur_constant_and_validation():
    assert np.allclose(gaussian_blur(np.full((9, 9), 0.3), 2.0), 0.3)
    with pytest.raises(ValueError, match="sigma"):
        gaussian_blur(np.zeros((4, 4)), 0)


def test_joint_bilateral_guidance_mismatch():
    with pytest.raises(ValueError, match="guidance"):
        joint_bilateral_filter(np.zeros((4, 4)), np.zeros((4, 5)))


def test_255_scale():
    out = rolling_guidance_filter(make_test_image() * 255.0, sigma_r=25.0)
    assert out[:, 40].mean() - out[:, 23].mean() > 130.0
