import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for contraharmonic_mean_filter."""

import numpy as np
import pytest

from contraharmonic_mean_filter.contraharmonic_mean_filter import (
    contraharmonic_mean_filter,
)
from contraharmonic_mean_filter.demo import (
    add_impulse_noise,
    make_clean_image,
    psnr,
)


def test_constant_image_unchanged_for_both_signs():
    image = np.full((10, 12), 77.0)
    assert np.allclose(contraharmonic_mean_filter(image, q=1.5), 77.0)
    assert np.allclose(contraharmonic_mean_filter(image, q=-1.5), 77.0)


def test_output_shape_and_dtype():
    image = np.random.default_rng(0).random((9, 11)) * 255.0
    out = contraharmonic_mean_filter(image, kernel_size=5, q=2.0)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_q_zero_is_arithmetic_mean():
    image = np.arange(9.0).reshape(3, 3) * 10.0 + 10.0  # 10..90
    out = contraharmonic_mean_filter(image, kernel_size=3, q=0)
    assert out[1, 1] == pytest.approx(50.0)


def test_q_minus_one_is_harmonic_mean():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    expected = 9.0 / np.sum(1.0 / image)
    out = contraharmonic_mean_filter(image, kernel_size=3, q=-1)
    assert out[1, 1] == pytest.approx(expected)


def test_q_one_known_value():
    image = np.array([[10., 20., 30.],
                      [40., 50., 60.],
                      [70., 80., 90.]])
    expected = np.sum(image ** 2) / np.sum(image)
    out = contraharmonic_mean_filter(image, kernel_size=3, q=1)
    assert out[1, 1] == pytest.approx(expected)


def test_positive_q_removes_pepper():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    centre = contraharmonic_mean_filter(image, q=1.5)[4, 4]
    assert centre == pytest.approx(100.0)


def test_negative_q_removes_salt():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 255.0
    centre = contraharmonic_mean_filter(image, q=-1.5)[4, 4]
    assert 100.0 < centre < 110.0  # arithmetic mean would give ~117.2


def test_wrong_sign_on_pepper_collapses_to_zero():
    image = np.full((9, 9), 100.0)
    image[4, 4] = 0.0
    out = contraharmonic_mean_filter(image, q=-1.5)
    assert out[4, 4] == 0.0
    assert out[0, 0] == pytest.approx(100.0)  # far corner unaffected


def test_all_zero_image_stays_zero_for_any_q():
    for q in (-2.0, -0.5, 0.0, 1.5):
        assert np.allclose(
            contraharmonic_mean_filter(np.zeros((6, 6)), q=q), 0.0)


def test_right_sign_psnr_improves_both_polarities():
    clean = make_clean_image()
    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    assert (psnr(clean, contraharmonic_mean_filter(peppered, q=1.5))[1]
            > psnr(clean, peppered)[1] + 5.0)
    assert (psnr(clean, contraharmonic_mean_filter(salted, q=-1.5))[1]
            > psnr(clean, salted)[1] + 5.0)


def test_input_not_mutated():
    image = np.full((7, 7), 100.0)
    original = image.copy()
    contraharmonic_mean_filter(image, q=1.5)
    assert np.array_equal(image, original)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 4, 3)),
    np.array([[np.nan, 1.0], [2.0, 3.0]]),
])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        contraharmonic_mean_filter(bad)


@pytest.mark.parametrize("kwargs", [
    {"kernel_size": 4},
    {"q": float("nan")},
    {"q": "high"},
])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        contraharmonic_mean_filter(np.full((9, 9), 100.0), **kwargs)
