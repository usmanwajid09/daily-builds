"""Tests for bayer_dithering."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from bayer_dithering.bayer_dithering import (
    bayer_dither,
    bayer_matrix,
    bayer_thresholds,
    block_mean_mse,
    compare_bayer,
    make_test_image,
    plain_threshold,
)


def test_bayer_2x2_exact():
    assert bayer_matrix(2).tolist() == [[0, 2], [3, 1]]


def test_bayer_matrices_are_permutations():
    for size in (2, 4, 8):
        matrix = bayer_matrix(size)
        assert matrix.shape == (size, size)
        assert sorted(matrix.ravel().tolist()) == list(range(size * size))


def test_bayer_recursion_quadrants():
    m4, m2 = bayer_matrix(4), bayer_matrix(2)
    assert (m4[:2, :2] == 4 * m2).all()
    assert (m4[:2, 2:] == 4 * m2 + 2).all()
    assert (m4[2:, :2] == 4 * m2 + 3).all()
    assert (m4[2:, 2:] == 4 * m2 + 1).all()


def test_thresholds_in_open_unit_interval():
    for size in (2, 4, 8):
        t = bayer_thresholds(size)
        assert t.min() > 0.0 and t.max() < 1.0
        assert t.mean() == pytest.approx(0.5)


def test_output_binary_and_shape():
    image = make_test_image(48, 40)
    out = bayer_dither(image, size=4)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 1}


def test_constant_black_and_white_exact():
    assert bayer_dither(np.zeros((16, 16))).sum() == 0
    assert bayer_dither(np.ones((16, 16))).sum() == 16 * 16


def test_constant_mid_gray_half_white():
    for size in (2, 4, 8):
        out = bayer_dither(np.full((32, 32), 0.5), size=size)
        assert out.mean() == pytest.approx(0.5)


def test_constant_gray_fraction_tracks_level():
    for level in (0.25, 0.75):
        out = bayer_dither(np.full((32, 32), level), size=4)
        assert out.mean() == pytest.approx(level, abs=0.03)


def test_mean_approximately_preserved():
    image = make_test_image()
    out = bayer_dither(image, size=4)
    assert abs(out.mean() - image.mean()) < 0.02


def test_block_tone_beats_plain_threshold():
    image = make_test_image()
    out = bayer_dither(image, size=4)
    assert block_mean_mse(image, out) < block_mean_mse(
        image, plain_threshold(image))


def test_compare_stats_keys_and_means():
    image = make_test_image()
    stats = compare_bayer(image, size=8)
    assert stats["input_mean"] == pytest.approx(image.mean())
    assert abs(stats["output_mean"] - stats["input_mean"]) < 0.02
    assert stats["output_block_mse"] < stats["threshold_block_mse"]


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = bayer_dither(image)
    assert (image == copy).all()
    assert (first == bayer_dither(image)).all()


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        bayer_matrix(3)
    with pytest.raises(ValueError):
        bayer_dither(make_test_image(16, 16), size=16)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        bayer_dither(np.zeros(16))                 # 1D
    with pytest.raises(ValueError):
        bayer_dither(np.zeros((4, 4, 3)))          # 3D
    with pytest.raises(ValueError):
        bayer_dither(np.empty((0, 4)))             # empty
    with pytest.raises(ValueError):
        bayer_dither(np.full((8, 8), np.nan))      # non-finite
    with pytest.raises(ValueError):
        bayer_dither(np.full((8, 8), 1.5))         # out of range
    with pytest.raises(ValueError):
        bayer_dither(np.full((8, 8), -0.1))        # out of range
