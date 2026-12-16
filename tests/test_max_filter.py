import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for max_filter."""

import numpy as np
import pytest

from max_filter.max_filter import max_filter
from max_filter.demo import add_impulse_noise, make_clean_image, psnr


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(max_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = max_filter(image, kernel_size=5)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_known_window_value():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    assert max_filter(image)[1, 1] == pytest.approx(90.0)


def test_bright_pixel_dilates_to_3x3_block():
    image = np.full((9, 9), 50.0)
    image[4, 4] = 200.0
    out = max_filter(image, kernel_size=3)
    assert np.allclose(out[3:6, 3:6], 200.0)
    assert out[2, 4] == pytest.approx(50.0)
    assert out[4, 6] == pytest.approx(50.0)


def test_kernel5_dilates_further_than_kernel3():
    image = np.full((11, 11), 50.0)
    image[5, 5] = 200.0
    out5 = max_filter(image, kernel_size=5)
    assert np.allclose(out5[3:8, 3:8], 200.0)
    assert out5[2, 5] == pytest.approx(50.0)


def test_pepper_impulse_removed():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    assert np.allclose(max_filter(image), 100.0)


def test_output_never_below_input():
    image = np.random.default_rng(1).random((12, 13)) * 255.0
    assert np.all(max_filter(image, kernel_size=5) >= image)


def test_larger_kernel_never_smaller_output():
    image = np.random.default_rng(2).random((12, 13)) * 255.0
    assert np.all(max_filter(image, kernel_size=5)
                  >= max_filter(image, kernel_size=3))


def test_colour_image_filtered_per_channel():
    image = np.zeros((7, 7, 3))
    image[:, :, 0] = 50.0
    image[3, 3, 0] = 0.0       # pepper in red only
    image[:, :, 1] = 100.0
    image[:, :, 2] = 150.0
    out = max_filter(image)
    assert out.shape == image.shape
    assert np.allclose(out[:, :, 0], 50.0)
    assert np.allclose(out[:, :, 1], 100.0)
    assert np.allclose(out[:, :, 2], 150.0)


def test_constant_padding_never_wins_maximum():
    image = np.full((6, 6), 100.0)
    assert np.allclose(max_filter(image, padding="constant"), 100.0)


def test_wrap_padding_uses_opposite_edge():
    image = np.full((6, 6), 100.0)
    image[:, -1] = 200.0
    out = max_filter(image, padding="wrap")
    assert out[3, 0] == pytest.approx(200.0)
    assert max_filter(image, padding="edge")[3, 0] == pytest.approx(100.0)


def test_pepper_noise_psnr_improves_but_salt_does_not():
    clean = make_clean_image()
    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    assert psnr(clean, max_filter(peppered))[1] > psnr(clean, peppered)[1]
    assert psnr(clean, max_filter(salted))[1] < psnr(clean, salted)[1]


def test_input_not_mutated():
    image = np.random.default_rng(3).random((8, 8)) * 255.0
    original = image.copy()
    max_filter(image, kernel_size=5)
    assert np.array_equal(image, original)


def test_invalid_padding_raises():
    with pytest.raises(ValueError, match="padding"):
        max_filter(np.full((5, 5), 10.0), padding="mirror")


def test_invalid_kernel_size_raises():
    image = np.full((5, 5), 10.0)
    for bad in (0, 1, 2, 4, -3, 3.0, "3", True):
        with pytest.raises(ValueError, match="kernel_size"):
            max_filter(image, kernel_size=bad)


def test_invalid_image_raises():
    with pytest.raises(ValueError, match="3 channels"):
        max_filter(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="empty"):
        max_filter(np.zeros((0, 5)))
    with pytest.raises(ValueError, match="finite"):
        max_filter(np.array([[np.inf] * 5] * 5))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        max_filter(np.full((5, 5), -1.0))
