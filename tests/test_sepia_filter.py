"""Tests for sepia_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from sepia_filter.sepia_filter import (
    apply_sepia,
    channel_means,
    make_test_image,
    sepia_matrix,
)


def test_known_pixel_exact():
    pixel = np.array([[[0.2, 0.4, 0.6]]])
    out = apply_sepia(pixel)[0, 0]
    assert out == pytest.approx([0.4996, 0.4450, 0.3466], abs=1e-9)


def test_black_stays_black_and_white_clips():
    assert apply_sepia(np.zeros((4, 4, 3))).max() == 0.0
    white = apply_sepia(np.ones((2, 2, 3)))[0, 0]
    # Row sums are 1.351 / 1.203 / 0.937, so R and G saturate.
    assert white == pytest.approx([1.0, 1.0, 0.937], abs=1e-9)


def test_gray_becomes_warm():
    gray = np.full((8, 8, 3), 0.5)
    r, g, b = channel_means(apply_sepia(gray))
    assert r > g > b


def test_strength_zero_is_identity():
    image = make_test_image(32, 24)
    assert np.allclose(apply_sepia(image, strength=0.0), image)


def test_strength_half_is_midpoint():
    image = make_test_image(32, 32)
    half = apply_sepia(image, strength=0.5)
    expected = 0.5 * image + 0.5 * apply_sepia(image, strength=1.0)
    assert np.allclose(half, expected)


def test_shape_and_float_range_preserved():
    image = make_test_image(40, 30)
    out = apply_sepia(image)
    assert out.shape == image.shape
    assert out.dtype == np.float64
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_uint8_roundtrip():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_sepia(image)
    assert out.dtype == np.uint8
    assert out.shape == image.shape
    # uint8 result matches the float path to within one level.
    float_out = apply_sepia(image.astype(np.float64) / 255.0)
    assert np.abs(out.astype(np.float64) / 255.0 - float_out).max() <= 1 / 255


def test_matrix_is_a_copy():
    matrix = sepia_matrix()
    matrix[0, 0] = 99.0
    assert sepia_matrix()[0, 0] == pytest.approx(0.393)


def test_channel_means_known():
    image = np.zeros((4, 4, 3))
    image[:, :, 0] = 1.0
    image[:, :, 2] = 0.5
    assert channel_means(image) == pytest.approx((1.0, 0.0, 0.5))


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_sepia(image)
    assert (image == copy).all()
    assert (first == apply_sepia(image)).all()


def test_invalid_strength_rejected():
    image = make_test_image(16, 16)
    for bad in (-0.1, 1.1, np.nan, np.inf, "strong"):
        with pytest.raises(ValueError):
            apply_sepia(image, strength=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_sepia(np.zeros((16, 16)))            # 2D, no channels
    with pytest.raises(ValueError):
        apply_sepia(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_sepia(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_sepia(np.full((8, 8, 3), np.nan))    # non-finite
    with pytest.raises(ValueError):
        apply_sepia(np.full((8, 8, 3), 1.5))       # float out of range
    with pytest.raises(ValueError):
        apply_sepia(np.full((8, 8, 3), -0.1))      # float out of range
    with pytest.raises(ValueError):
        apply_sepia(np.zeros((8, 8, 3), dtype=np.int32))  # int, not uint8
