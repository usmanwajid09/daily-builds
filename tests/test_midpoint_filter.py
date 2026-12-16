import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for midpoint_filter."""

import numpy as np
import pytest

from midpoint_filter.midpoint_filter import midpoint_filter
from midpoint_filter.demo import (
    add_salt_and_pepper,
    add_uniform_noise,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(midpoint_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = midpoint_filter(image, kernel_size=5)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_known_window_value():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    assert midpoint_filter(image)[1, 1] == pytest.approx((90. + 10.) / 2.)


def test_salt_and_pepper_in_window_give_127_5():
    image = np.full((9, 9), 100.0)
    image[4, 3] = 0.0
    image[4, 5] = 255.0
    assert midpoint_filter(image)[4, 4] == pytest.approx(127.5)


def test_output_within_global_range():
    image = np.random.default_rng(1).random((12, 13)) * 200.0 + 20.0
    out = midpoint_filter(image, kernel_size=5)
    assert out.min() >= image.min()
    assert out.max() <= image.max()


def test_colour_image_filtered_per_channel():
    image = np.zeros((7, 7, 3))
    image[:, :, 0] = 50.0
    image[:, :, 1] = 100.0
    image[3, 3, 1] = 200.0
    image[:, :, 2] = 150.0
    out = midpoint_filter(image)
    assert out.shape == image.shape
    assert np.allclose(out[:, :, 0], 50.0)
    assert out[3, 3, 1] == pytest.approx(150.0)  # (200 + 100) / 2
    assert np.allclose(out[:, :, 2], 150.0)


def test_constant_padding_pulls_corner_toward_zero():
    image = np.full((6, 6), 100.0)
    edge = midpoint_filter(image, padding="edge")
    constant = midpoint_filter(image, padding="constant")
    assert np.allclose(edge, 100.0)
    # Corner window contains padded zeros: (100 + 0) / 2.
    assert constant[0, 0] == pytest.approx(50.0)
    assert constant[3, 3] == pytest.approx(100.0)  # interior unaffected


def test_wrap_padding_uses_opposite_edge():
    image = np.full((6, 6), 100.0)
    image[:, -1] = 200.0
    out = midpoint_filter(image, padding="wrap")
    # Left-edge window wraps to the bright right column.
    assert out[3, 0] == pytest.approx(150.0)


def test_reflect_padding_accepted_and_differs_from_constant():
    image = np.arange(36.0).reshape(6, 6) * 5.0
    reflected = midpoint_filter(image, padding="reflect")
    constant = midpoint_filter(image, padding="constant")
    assert reflected.shape == image.shape
    assert not np.allclose(reflected, constant)


def test_uniform_noise_psnr_improves():
    clean = make_clean_image()
    noisy = add_uniform_noise(clean, amplitude=40.0, seed=0)
    assert psnr(clean, midpoint_filter(noisy))[1] > psnr(clean, noisy)[1]


def test_salt_and_pepper_is_the_failure_mode():
    clean = make_clean_image()
    impulse = add_salt_and_pepper(clean, density=0.10, seed=0)
    uniform = add_uniform_noise(clean, amplitude=40.0, seed=0)
    assert (psnr(clean, midpoint_filter(impulse))[1]
            < psnr(clean, midpoint_filter(uniform))[1])


def test_input_not_mutated():
    image = np.random.default_rng(2).random((8, 8)) * 255.0
    original = image.copy()
    midpoint_filter(image, kernel_size=5)
    assert np.array_equal(image, original)


def test_invalid_padding_raises():
    with pytest.raises(ValueError, match="padding"):
        midpoint_filter(np.full((5, 5), 10.0), padding="mirror")


def test_invalid_kernel_size_raises():
    image = np.full((5, 5), 10.0)
    for bad in (0, 1, 2, 4, -3, 3.0, "3", True):
        with pytest.raises(ValueError, match="kernel_size"):
            midpoint_filter(image, kernel_size=bad)


def test_invalid_image_raises():
    with pytest.raises(ValueError, match="3 channels"):
        midpoint_filter(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="empty"):
        midpoint_filter(np.zeros((0, 5)))
    with pytest.raises(ValueError, match="finite"):
        midpoint_filter(np.array([[np.nan] * 5] * 5))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        midpoint_filter(np.full((5, 5), 300.0))
