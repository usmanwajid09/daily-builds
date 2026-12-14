"""Tests for surface_blur_filter."""

import numpy as np
import pytest

from surface_blur_filter import (
    edge_contrast,
    range_weight,
    spatial_kernel,
    surface_blur,
)
from surface_blur_filter.demo import make_test_image


def test_flat_image_unchanged():
    assert np.allclose(surface_blur(np.full((12, 15), 0.4)), 0.4)


def test_flat_rgb_unchanged():
    image = np.zeros((8, 9, 3))
    image[:] = [0.1, 0.5, 0.9]
    out = surface_blur(image, radius=3, threshold=0.1)
    assert out.shape == image.shape
    assert np.allclose(out, image)


def test_clean_step_edge_exactly_preserved():
    # Difference across the step (0.6) exceeds the threshold, so no
    # neighbour across the edge ever contributes.
    image = np.full((20, 40), 0.2)
    image[:, 20:] = 0.8
    out = surface_blur(image, radius=4, threshold=0.15)
    assert np.allclose(out, image)


def test_noise_reduced_in_flat_region():
    image = make_test_image()
    out = surface_blur(image, radius=4, threshold=0.15)
    assert out[:, :25].std() < 0.6 * image[:, :25].std()
    assert abs(out[:, :25].mean() - 0.2) < 0.02


def test_edge_contrast_survives_noise():
    image = make_test_image()
    out = surface_blur(image, radius=4, threshold=0.15)
    assert edge_contrast(out, 29) > 0.55


def test_tiny_threshold_barely_changes_image():
    image = make_test_image()
    out = surface_blur(image, radius=3, threshold=0.001)
    assert np.abs(out - image).mean() < 0.01


def test_large_threshold_smooths_more():
    image = make_test_image()
    gentle = surface_blur(image, radius=3, threshold=0.05)
    strong = surface_blur(image, radius=3, threshold=0.5)
    assert strong[:, :25].std() < gentle[:, :25].std()


def test_range_weight_values():
    assert range_weight(0.0, 0.2) == pytest.approx(1.0)
    assert range_weight(0.1, 0.2) == pytest.approx(0.5)
    assert range_weight(0.2, 0.2) == pytest.approx(0.0)
    assert range_weight(0.9, 0.2) == pytest.approx(0.0)
    weights = range_weight(np.array([0.0, 0.1, 0.3]), 0.2)
    assert np.allclose(weights, [1.0, 0.5, 0.0])


def test_spatial_kernel_shape_and_centre():
    kernel = spatial_kernel(2)
    assert kernel.shape == (5, 5)
    assert kernel[2, 2] == pytest.approx(1.0)
    assert kernel[2, 2] > kernel[2, 3] > kernel[0, 0] > 0.0


def test_output_range_and_input_not_modified():
    image = make_test_image()
    original = image.copy()
    out = surface_blur(image, radius=5, threshold=0.2)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(image, original)


def test_edge_contrast_helper_validation():
    image = np.zeros((4, 6))
    image[:, 3:] = 1.0
    assert edge_contrast(image, 2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        edge_contrast(image, 5)
    with pytest.raises(ValueError):
        edge_contrast(image, -1)


def test_invalid_radius():
    for radius in [0, -2, 1.5, "3", True]:
        with pytest.raises(ValueError):
            surface_blur(np.zeros((5, 5)), radius=radius)


def test_invalid_threshold():
    for threshold in [0.0, -0.1, 1.5, np.inf, "x"]:
        with pytest.raises(ValueError):
            surface_blur(np.zeros((5, 5)), threshold=threshold)


def test_invalid_image():
    bad = [np.zeros((5,)), np.zeros((5, 5, 4)), np.zeros((0, 5)),
           np.full((5, 5), 1.2), np.full((5, 5), np.nan)]
    for image in bad:
        with pytest.raises(ValueError):
            surface_blur(image)
