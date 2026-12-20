"""Tests for oil_painting_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from oil_painting_filter.oil_painting_filter import (
    apply_oil_painting,
    intensity_bins,
    make_test_image,
    mean_gradient_magnitude,
)


def _noisy(seed=7):
    clean = make_test_image(64, 64)
    rng = np.random.default_rng(seed)
    return clean, np.clip(clean + rng.normal(0.0, 0.08, clean.shape), 0.0, 1.0)


def test_constant_image_unchanged():
    image = np.full((16, 16, 3), (0.3, 0.6, 0.9))
    assert np.allclose(apply_oil_painting(image), image)
    assert np.allclose(apply_oil_painting(image, radius=5, levels=2), image)


def test_single_pixel_unchanged():
    image = np.array([[[0.2, 0.5, 0.8]]])
    assert np.allclose(apply_oil_painting(image), image)


def test_majority_colour_wins_over_centre_outlier():
    image = np.tile(np.array([1.0, 0.0, 0.0]), (3, 3, 1))  # red
    image[1, 1] = (0.0, 0.0, 1.0)                            # blue centre
    out = apply_oil_painting(image, radius=1, levels=10)
    assert out[1, 1] == pytest.approx([1.0, 0.0, 0.0])


def test_strong_edge_is_preserved():
    image = np.zeros((16, 16, 3))
    image[:, 8:] = 1.0
    out = apply_oil_painting(image, radius=2, levels=10)
    assert np.allclose(out[:, :6], 0.0)    # far from the edge: pure black
    assert np.allclose(out[:, 10:], 1.0)   # far from the edge: pure white
    # No grey smear anywhere: every pixel is black or white.
    assert set(np.unique(out)).issubset({0.0, 1.0})


def test_intensity_bins_known_values():
    image = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
                       [1.0, 0.0, 0.0], [0.55, 0.55, 0.55]]])
    assert intensity_bins(image, levels=10)[0].tolist() == [0, 9, 2, 5]
    assert intensity_bins(image, levels=2)[0].tolist() == [0, 1, 0, 1]


def test_smoothing_reduces_roughness_and_colour_count():
    _, noisy = _noisy()
    out = apply_oil_painting(noisy, radius=2, levels=10)
    assert mean_gradient_magnitude(out) < mean_gradient_magnitude(noisy)
    noisy_colours = len(np.unique(np.rint(noisy * 255).reshape(-1, 3), axis=0))
    out_colours = len(np.unique(np.rint(out * 255).reshape(-1, 3), axis=0))
    assert out_colours < noisy_colours


def test_output_closer_to_clean_than_noisy_input():
    clean, noisy = _noisy()
    out = apply_oil_painting(noisy, radius=2, levels=10)
    assert np.mean((out - clean) ** 2) < np.mean((noisy - clean) ** 2)


def test_mean_colour_roughly_preserved():
    image = make_test_image(48, 48)
    out = apply_oil_painting(image, radius=2, levels=10)
    assert out.mean() == pytest.approx(image.mean(), abs=0.05)


def test_mean_gradient_magnitude_known():
    assert mean_gradient_magnitude(np.zeros((8, 8, 3))) == pytest.approx(0.0)
    stripes = np.zeros((8, 8, 3))
    stripes[:, ::2] = 1.0
    assert mean_gradient_magnitude(stripes) > 0.4


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_oil_painting(image, radius=1)
    assert out.dtype == np.uint8 and out.shape == image.shape
    flat = np.full((8, 8, 3), 200, dtype=np.uint8)
    assert (apply_oil_painting(flat) == 200).all()
    float_out = apply_oil_painting(make_test_image(32, 32), radius=1)
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_radius_larger_than_image_still_works():
    image = make_test_image(8, 8)
    out = apply_oil_painting(image, radius=5, levels=4)
    assert out.shape == image.shape
    assert np.all(np.isfinite(out))


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_oil_painting(image, radius=1)
    assert (image == copy).all()
    assert (first == apply_oil_painting(image, radius=1)).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(64, 2)


def test_invalid_radius_and_levels_rejected():
    image = make_test_image(16, 16)
    for bad in (0, 6, 1.5, "2", True, None):
        with pytest.raises(ValueError):
            apply_oil_painting(image, radius=bad)
    for bad in (0, 1, 33, 2.5, "10", False):
        with pytest.raises(ValueError):
            apply_oil_painting(image, levels=bad)
        with pytest.raises(ValueError):
            intensity_bins(image, levels=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_oil_painting(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_oil_painting(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_oil_painting(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_oil_painting(np.full((8, 8, 3), np.inf))   # non-finite
    with pytest.raises(ValueError):
        apply_oil_painting(np.full((8, 8, 3), 1.5))       # out of range
    with pytest.raises(ValueError):
        mean_gradient_magnitude(np.zeros((8, 8, 3), dtype=np.int32))
