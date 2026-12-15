import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for geometric_mean_filter."""

import numpy as np
import pytest

from geometric_mean_filter.geometric_mean_filter import geometric_mean_filter
from geometric_mean_filter.demo import (
    add_gaussian_noise,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(geometric_mean_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 200.0 + 10.0
    out = geometric_mean_filter(image, kernel_size=5)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_known_window_value():
    image = np.array([[1., 2., 4.],
                      [8., 16., 32.],
                      [64., 128., 255.]])
    expected = np.exp(np.log(image).mean())
    assert geometric_mean_filter(image)[1, 1] == pytest.approx(expected)


def test_never_exceeds_arithmetic_mean():
    # AM-GM inequality, window by window, on a positive random image.
    image = np.random.default_rng(1).random((12, 13)) * 240.0 + 5.0
    out = geometric_mean_filter(image, kernel_size=3)
    padded = np.pad(image, 1, mode="edge")
    arith = sum(padded[dy:dy + 12, dx:dx + 13]
                for dy in range(3) for dx in range(3)) / 9.0
    assert np.all(out <= arith + 1e-9)


def test_zero_in_window_gives_exact_zero():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    out = geometric_mean_filter(image)
    assert out[4, 4] == 0.0
    assert out[3, 3] == 0.0          # window touches the pepper pixel
    assert out[0, 0] == pytest.approx(100.0)  # far corner unaffected


def test_all_zero_image_stays_zero():
    assert np.allclose(geometric_mean_filter(np.zeros((6, 6))), 0.0)


def test_salt_impulse_only_mildly_raises_centre():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 255.0
    centre = geometric_mean_filter(image)[4, 4]
    assert centre == pytest.approx(100.0 * (2.55 ** (1.0 / 9.0)))
    assert centre < 115.0  # arithmetic mean would give ~117.2


def test_gaussian_noise_psnr_improves():
    clean = make_clean_image()
    noisy = add_gaussian_noise(clean, sigma=18.0, seed=0)
    filtered = geometric_mean_filter(noisy, kernel_size=3)
    assert psnr(clean, filtered)[1] > psnr(clean, noisy)[1] + 1.0


def test_input_not_mutated():
    image = np.full((7, 7), 100.0)
    original = image.copy()
    geometric_mean_filter(image)
    assert np.array_equal(image, original)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4, 3)),
    np.zeros((0, 4)),
    np.array([[np.nan, 1.0], [2.0, 3.0]]),
    np.array([[-5.0, 1.0], [2.0, 3.0]]),
])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        geometric_mean_filter(bad)


@pytest.mark.parametrize("kernel_size", [4, 1, 3.5])
def test_invalid_kernel_size_rejected(kernel_size):
    with pytest.raises(ValueError):
        geometric_mean_filter(np.full((9, 9), 100.0),
                              kernel_size=kernel_size)
