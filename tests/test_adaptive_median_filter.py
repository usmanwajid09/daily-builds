import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for adaptive_median_filter."""

import numpy as np
import pytest

from adaptive_median_filter.adaptive_median_filter import (
    adaptive_median_filter,
)
from adaptive_median_filter.demo import (
    add_salt_and_pepper,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(adaptive_median_filter(image), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = adaptive_median_filter(image)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_salt_impulse_removed():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 255.0
    assert adaptive_median_filter(image)[4, 4] == pytest.approx(100.0)


def test_pepper_impulse_removed():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    assert adaptive_median_filter(image)[4, 4] == pytest.approx(100.0)


def test_clean_centre_pixel_preserved():
    # Centre value differs from the window median but is not an
    # impulse, so Level B must keep it exactly (detail preservation).
    image = np.array([[50., 60., 70., 80., 90.],
                      [55., 65., 75., 85., 95.],
                      [60., 70., 88., 90., 100.],
                      [65., 75., 85., 95., 105.],
                      [70., 80., 90., 100., 110.]])
    # 3x3 window median is 85, min 65, max 95: 88 is clean, keep it.
    assert adaptive_median_filter(image)[2, 2] == pytest.approx(88.0)


def test_window_grows_past_dense_impulse_cluster():
    # The whole central 3x3 is impulses, so a fixed 3x3 median fails;
    # growing to 5x5 finds the clean 100 background.
    image = np.full((9, 9), 100.0)
    image[3:6, 3:6] = [[0., 255., 0.],
                       [255., 0., 255.],
                       [0., 255., 0.]]
    out = adaptive_median_filter(image, max_size=7)
    assert out[4, 4] == pytest.approx(100.0)


def test_dense_impulse_noise_psnr_improves():
    clean = make_clean_image()
    noisy = add_salt_and_pepper(clean, density=0.25, seed=0)
    filtered = adaptive_median_filter(noisy, max_size=7)
    assert psnr(clean, filtered)[1] > psnr(clean, noisy)[1] + 10.0


def test_input_not_mutated_and_list_accepted():
    image = [[100.0] * 5 for _ in range(5)]
    image[2][2] = 255.0
    out = adaptive_median_filter(image)
    assert image[2][2] == 255.0
    assert out[2, 2] == pytest.approx(100.0)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4, 3)),                 # not 2-D
    np.array([[np.nan, 1.0], [2.0, 3.0]]),
    np.array([[300.0, 1.0], [2.0, 3.0]]),  # above 255
    np.array([[-1.0, 1.0], [2.0, 3.0]]),   # below 0
])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        adaptive_median_filter(bad)


@pytest.mark.parametrize("kwargs", [
    {"max_size": 6},                     # even
    {"max_size": 1},                     # too small
    {"initial_size": 4},                 # even
    {"max_size": 5, "initial_size": 7},  # initial exceeds max
])
def test_invalid_sizes_rejected(kwargs):
    with pytest.raises(ValueError):
        adaptive_median_filter(np.full((9, 9), 100.0), **kwargs)
