import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for alpha_trimmed_mean_filter."""

import numpy as np
import pytest

from alpha_trimmed_mean_filter.alpha_trimmed_mean_filter import (
    alpha_trimmed_mean_filter,
)
from alpha_trimmed_mean_filter.demo import (
    add_mixed_noise,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged():
    image = np.full((10, 12), 77.0)
    assert np.allclose(alpha_trimmed_mean_filter(image, d=4), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = alpha_trimmed_mean_filter(image, kernel_size=5, d=6)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_d_zero_is_arithmetic_mean():
    image = np.arange(9.0).reshape(3, 3) * 10.0  # 0..80
    out = alpha_trimmed_mean_filter(image, kernel_size=3, d=0)
    assert out[1, 1] == pytest.approx(40.0)


def test_trimming_discards_both_tails():
    # Values 0,10,...,80 with d=2: drop 0 and 80, mean of 10..70 = 40;
    # use asymmetric values so trimming changes the answer vs the mean.
    image = np.array([[0., 10., 20.],
                      [30., 40., 50.],
                      [60., 70., 255.]])
    out = alpha_trimmed_mean_filter(image, kernel_size=3, d=2)
    assert out[1, 1] == pytest.approx(np.mean([10, 20, 30, 40, 50, 60, 70]))


def test_max_trim_in_3x3_is_median():
    image = np.array([[0., 10., 20.],
                      [30., 200., 50.],
                      [60., 70., 80.]])
    out = alpha_trimmed_mean_filter(image, kernel_size=3, d=8)
    assert out[1, 1] == pytest.approx(50.0)  # median of the 9 values


def test_salt_and_pepper_impulses_ignored():
    salt = np.full((9, 9), 100.0)
    salt[4, 4] = 255.0
    pepper = np.full((9, 9), 100.0)
    pepper[4, 4] = 0.0
    assert alpha_trimmed_mean_filter(salt, d=2)[4, 4] == pytest.approx(100.0)
    assert alpha_trimmed_mean_filter(pepper, d=2)[4, 4] == pytest.approx(100.0)


def test_mixed_noise_psnr_improves():
    clean = make_clean_image()
    noisy = add_mixed_noise(clean, sigma=12.0, density=0.10, seed=0)
    filtered = alpha_trimmed_mean_filter(noisy, kernel_size=5, d=8)
    assert psnr(clean, filtered)[1] > psnr(clean, noisy)[1] + 5.0


def test_input_not_mutated():
    image = np.full((7, 7), 100.0)
    image[3, 3] = 255.0
    original = image.copy()
    alpha_trimmed_mean_filter(image, d=2)
    assert np.array_equal(image, original)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4, 3)),
    np.zeros((0, 4)),
    np.array([[np.inf, 1.0], [2.0, 3.0]]),
    np.array([[300.0, 1.0], [2.0, 3.0]]),
])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        alpha_trimmed_mean_filter(bad)


@pytest.mark.parametrize("kwargs", [
    {"kernel_size": 4},              # even kernel
    {"d": 3},                        # odd d
    {"d": -2},                       # negative d
    {"kernel_size": 3, "d": 10},     # d >= window area (9)
])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        alpha_trimmed_mean_filter(np.full((9, 9), 100.0), **kwargs)
