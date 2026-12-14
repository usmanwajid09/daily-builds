"""Tests for shock_filter."""

import numpy as np
import pytest

from shock_filter import (
    gaussian_blur,
    gradient_magnitude,
    laplacian,
    max_edge_gradient,
    shock_filter,
    shock_step,
)
from shock_filter.demo import make_blurred_step


def test_flat_image_unchanged():
    image = np.full((12, 15), 0.4)
    assert np.allclose(shock_filter(image, iterations=10), 0.4)


def test_zero_iterations_returns_copy():
    image = make_blurred_step()
    out = shock_filter(image, iterations=0)
    assert np.array_equal(out, image)
    assert out is not image


def test_blurred_step_gets_steeper():
    blurred = make_blurred_step()
    sharpened = shock_filter(blurred, iterations=10, dt=0.1, sigma=1.0)
    assert max_edge_gradient(sharpened) > 1.5 * max_edge_gradient(blurred)


def test_dark_side_darkens_bright_side_brightens():
    blurred = make_blurred_step()
    sharpened = shock_filter(blurred, iterations=10, dt=0.1, sigma=1.0)
    # Just left of the edge centre the value drops towards 0.2;
    # just right of it the value rises towards 0.8.
    assert sharpened[:, 29].mean() < blurred[:, 29].mean()
    assert sharpened[:, 30].mean() > blurred[:, 30].mean()


def test_output_stays_in_range_and_input_untouched():
    blurred = make_blurred_step()
    original = blurred.copy()
    out = shock_filter(blurred, iterations=20, dt=0.2)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(blurred, original)


def test_rgb_supported():
    image = np.zeros((10, 20, 3))
    image[:, :10] = [0.8, 0.2, 0.2]
    image[:, 10:] = [0.2, 0.2, 0.8]
    blurred = gaussian_blur(image, sigma=1.5)
    out = shock_filter(blurred, iterations=5, dt=0.1)
    assert out.shape == image.shape
    assert max_edge_gradient(out) > max_edge_gradient(blurred)


def test_single_step_matches_filter():
    blurred = make_blurred_step()
    assert np.allclose(shock_filter(blurred, iterations=1, dt=0.1),
                       shock_step(blurred, dt=0.1))


def test_laplacian_of_flat_is_zero():
    assert np.allclose(laplacian(np.full((6, 6), 0.3)), 0.0)


def test_gradient_magnitude_of_ramp():
    ramp = np.tile(np.linspace(0.0, 1.0, 11), (5, 1))
    grad = gradient_magnitude(ramp)
    # Interior slope is 0.1 per pixel everywhere.
    assert np.allclose(grad[:, 1:-1], 0.1)


def test_gaussian_blur_preserves_flat_and_softens_step():
    assert np.allclose(gaussian_blur(np.full((8, 8), 0.6), 1.0), 0.6)
    step = np.zeros((5, 11))
    step[:, 6:] = 1.0
    blurred = gaussian_blur(step, sigma=1.0)
    assert 0.0 < blurred[2, 5] < blurred[2, 6] < 1.0


def test_more_iterations_sharpen_more():
    blurred = make_blurred_step()
    few = shock_filter(blurred, iterations=3, dt=0.1)
    many = shock_filter(blurred, iterations=10, dt=0.1)
    assert max_edge_gradient(many) > max_edge_gradient(few)


def test_invalid_iterations():
    for iterations in [-1, 1.5, "3", True]:
        with pytest.raises(ValueError):
            shock_filter(np.zeros((5, 5)), iterations=iterations)


def test_invalid_dt_and_sigma():
    image = np.zeros((5, 5))
    for kwargs in [{"dt": 0.0}, {"dt": -0.1}, {"dt": 0.6},
                   {"sigma": 0.0}, {"sigma": -1.0}]:
        with pytest.raises(ValueError):
            shock_filter(image, **kwargs)


def test_invalid_image():
    bad = [np.zeros((5,)), np.zeros((5, 5, 2)), np.zeros((0, 5)),
           np.full((5, 5), 2.0), np.full((5, 5), np.inf)]
    for image in bad:
        with pytest.raises(ValueError):
            shock_filter(image)
