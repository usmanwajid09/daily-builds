import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for harmonic_mean_filter."""

import numpy as np
import pytest

from harmonic_mean_filter.harmonic_mean_filter import harmonic_mean_filter
from harmonic_mean_filter.demo import (
    add_impulse_noise,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(harmonic_mean_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 200.0 + 10.0
    out = harmonic_mean_filter(image, kernel_size=5)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_known_window_value():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    expected = 9.0 / np.sum(1.0 / image)
    assert harmonic_mean_filter(image)[1, 1] == pytest.approx(expected)


def test_never_exceeds_geometric_mean():
    # HM <= GM <= AM, window by window, on a positive random image.
    image = np.random.default_rng(1).random((12, 13)) * 240.0 + 5.0
    out = harmonic_mean_filter(image, kernel_size=3)
    padded = np.pad(image, 1, mode="edge")
    log_mean = sum(np.log(padded[dy:dy + 12, dx:dx + 13])
                   for dy in range(3) for dx in range(3)) / 9.0
    assert np.all(out <= np.exp(log_mean) + 1e-9)


def test_salt_impulse_barely_moves_centre():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 255.0
    centre = harmonic_mean_filter(image)[4, 4]
    assert centre == pytest.approx(9.0 / (8.0 / 100.0 + 1.0 / 255.0))
    assert centre < 110.0  # arithmetic mean would give ~117.2


def test_pepper_zero_collapses_window_to_zero():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    out = harmonic_mean_filter(image)
    assert out[4, 4] == 0.0
    assert out[3, 5] == 0.0          # window touches the pepper pixel
    assert out[0, 0] == pytest.approx(100.0)  # far corner unaffected


def test_all_zero_image_stays_zero():
    assert np.allclose(harmonic_mean_filter(np.zeros((6, 6))), 0.0)


def test_salt_noise_psnr_improves_but_pepper_does_not():
    clean = make_clean_image()
    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    assert (psnr(clean, harmonic_mean_filter(salted))[1]
            > psnr(clean, salted)[1] + 5.0)
    assert (psnr(clean, harmonic_mean_filter(peppered))[1]
            < psnr(clean, peppered)[1])


def test_input_not_mutated():
    image = np.full((7, 7), 100.0)
    original = image.copy()
    harmonic_mean_filter(image)
    assert np.array_equal(image, original)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4, 3)),
    np.zeros((0, 4)),
    np.array([[np.inf, 1.0], [2.0, 3.0]]),
    np.array([[300.0, 1.0], [2.0, 3.0]]),
])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        harmonic_mean_filter(bad)


@pytest.mark.parametrize("kernel_size", [4, 1, 3.5])
def test_invalid_kernel_size_rejected(kernel_size):
    with pytest.raises(ValueError):
        harmonic_mean_filter(np.full((9, 9), 100.0),
                             kernel_size=kernel_size)
