import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for min_filter."""

import numpy as np
import pytest

from min_filter.min_filter import min_filter
from min_filter.demo import add_impulse_noise, make_clean_image, psnr


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(min_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = min_filter(image, kernel_size=5)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_known_window_value():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    assert min_filter(image)[1, 1] == pytest.approx(10.0)


def test_dark_pixel_grows_to_3x3_block():
    image = np.full((9, 9), 200.0)
    image[4, 4] = 50.0
    out = min_filter(image, kernel_size=3)
    assert np.allclose(out[3:6, 3:6], 50.0)
    assert out[2, 4] == pytest.approx(200.0)
    assert out[4, 6] == pytest.approx(200.0)


def test_kernel5_grows_further_than_kernel3():
    image = np.full((11, 11), 200.0)
    image[5, 5] = 50.0
    out5 = min_filter(image, kernel_size=5)
    assert np.allclose(out5[3:8, 3:8], 50.0)
    assert out5[2, 5] == pytest.approx(200.0)


def test_salt_impulse_removed():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 255.0
    assert np.allclose(min_filter(image), 100.0)


def test_output_never_above_input():
    image = np.random.default_rng(1).random((12, 13)) * 255.0
    assert np.all(min_filter(image, kernel_size=5) <= image)


def test_larger_kernel_never_larger_output():
    image = np.random.default_rng(2).random((12, 13)) * 255.0
    assert np.all(min_filter(image, kernel_size=5)
                  <= min_filter(image, kernel_size=3))


def test_colour_image_filtered_per_channel():
    image = np.zeros((7, 7, 3))
    image[:, :, 0] = 50.0
    image[3, 3, 0] = 255.0     # salt in red only
    image[:, :, 1] = 100.0
    image[:, :, 2] = 150.0
    out = min_filter(image)
    assert out.shape == image.shape
    assert np.allclose(out[:, :, 0], 50.0)
    assert np.allclose(out[:, :, 1], 100.0)
    assert np.allclose(out[:, :, 2], 150.0)


def test_constant_padding_blackens_border():
    image = np.full((6, 6), 100.0)
    out = min_filter(image, padding="constant")
    assert out[0, 0] == pytest.approx(0.0)
    assert out[3, 3] == pytest.approx(100.0)  # interior unaffected
    assert np.allclose(min_filter(image, padding="edge"), 100.0)


def test_wrap_padding_uses_opposite_edge():
    image = np.full((6, 6), 100.0)
    image[:, -1] = 20.0
    out = min_filter(image, padding="wrap")
    assert out[3, 0] == pytest.approx(20.0)
    assert min_filter(image, padding="edge")[3, 0] == pytest.approx(100.0)


def test_salt_noise_psnr_improves_but_pepper_does_not():
    clean = make_clean_image()
    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    assert psnr(clean, min_filter(salted))[1] > psnr(clean, salted)[1]
    assert psnr(clean, min_filter(peppered))[1] < psnr(clean, peppered)[1]


def test_input_not_mutated():
    image = np.random.default_rng(3).random((8, 8)) * 255.0
    original = image.copy()
    min_filter(image, kernel_size=5)
    assert np.array_equal(image, original)


def test_invalid_padding_raises():
    with pytest.raises(ValueError, match="padding"):
        min_filter(np.full((5, 5), 10.0), padding="mirror")


def test_invalid_kernel_size_raises():
    image = np.full((5, 5), 10.0)
    for bad in (0, 1, 2, 4, -3, 3.0, "3", True):
        with pytest.raises(ValueError, match="kernel_size"):
            min_filter(image, kernel_size=bad)


def test_invalid_image_raises():
    with pytest.raises(ValueError, match="3 channels"):
        min_filter(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="empty"):
        min_filter(np.zeros((0, 5)))
    with pytest.raises(ValueError, match="finite"):
        min_filter(np.array([[np.nan] * 5] * 5))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        min_filter(np.full((5, 5), 256.0))
