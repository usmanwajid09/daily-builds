"""Tests for solarize_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from solarize_filter.solarize_filter import (
    apply_solarize,
    inverted_fraction,
    make_test_image,
    solarize_curve,
)


def test_below_threshold_unchanged():
    image = np.full((8, 8, 3), 0.25)
    assert np.allclose(apply_solarize(image, threshold=0.5), image)


def test_above_threshold_inverted():
    image = np.full((8, 8, 3), 0.8)
    assert np.allclose(apply_solarize(image, threshold=0.5), 0.2)


def test_at_threshold_is_inverted():
    image = np.full((4, 4, 3), 0.5)
    assert np.allclose(apply_solarize(image, threshold=0.5), 0.5)
    image = np.full((4, 4, 3), 0.75)
    assert np.allclose(apply_solarize(image, threshold=0.75), 0.25)


def test_threshold_zero_inverts_everything():
    image = make_test_image(32, 32)
    assert np.allclose(apply_solarize(image, threshold=0.0), 1.0 - image)


def test_threshold_one_only_white_flips():
    image = np.array([[[1.0, 0.99, 0.0]]])
    out = apply_solarize(image, threshold=1.0)[0, 0]
    assert out == pytest.approx([0.0, 0.99, 0.0])


def test_per_channel_independence():
    pixel = np.array([[[0.2, 0.6, 0.9]]])
    out = apply_solarize(pixel, threshold=0.5)[0, 0]
    assert out == pytest.approx([0.2, 0.4, 0.1])


def test_curve_is_v_shaped_with_peak_at_threshold():
    ramp = np.linspace(0.0, 1.0, 101)
    curve = solarize_curve(ramp, threshold=0.5)
    assert curve[0] == pytest.approx(0.0)
    assert curve[49] == pytest.approx(0.49)
    assert curve[50] == pytest.approx(0.5)   # peak: 1 - 0.5
    assert curve[51] == pytest.approx(0.49)
    assert curve[-1] == pytest.approx(0.0)


def test_inverted_fraction_known():
    image = np.zeros((10, 10, 3))
    image[:5] = 1.0  # half the pixels, all channels, above 0.5
    assert inverted_fraction(image, 0.5) == pytest.approx(0.5)
    assert inverted_fraction(image, 0.0) == pytest.approx(1.0)
    assert inverted_fraction(np.zeros((4, 4, 3)), 0.5) == pytest.approx(0.0)


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_solarize(image, threshold=0.5)
    assert out.dtype == np.uint8 and out.shape == image.shape
    # 255 >= threshold -> inverted to 0; 0 stays 0.
    extremes = np.array([[[255, 0, 128]]], dtype=np.uint8)
    assert apply_solarize(extremes, threshold=0.5)[0, 0].tolist() == \
        [0, 0, 127]
    float_out = apply_solarize(make_test_image(32, 32))
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_output_never_exceeds_threshold_peak():
    # With threshold 0.5 the output can never exceed 0.5.
    out = apply_solarize(make_test_image(64, 64), threshold=0.5)
    assert out.max() <= 0.5 + 1e-12


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_solarize(image)
    assert (image == copy).all()
    assert (first == apply_solarize(image)).all()


def test_invalid_threshold_rejected():
    image = make_test_image(16, 16)
    for bad in (-0.1, 1.1, np.nan, np.inf, "mid"):
        with pytest.raises(ValueError):
            apply_solarize(image, threshold=bad)
        with pytest.raises(ValueError):
            inverted_fraction(image, threshold=bad)


def test_invalid_curve_values_rejected():
    with pytest.raises(ValueError):
        solarize_curve(np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        solarize_curve(np.array([np.nan]))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_solarize(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_solarize(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_solarize(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_solarize(np.full((8, 8, 3), np.inf))    # non-finite
    with pytest.raises(ValueError):
        apply_solarize(np.full((8, 8, 3), 2.0))       # out of range
    with pytest.raises(ValueError):
        apply_solarize(np.zeros((8, 8, 3), dtype=np.int32))
