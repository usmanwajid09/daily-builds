"""Tests for cluster_dot_dithering."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from cluster_dot_dithering.cluster_dot_dithering import (
    block_mean_mse,
    cluster_dot_dither,
    cluster_matrix,
    cluster_thresholds,
    compare_cluster_dot,
    make_test_image,
    plain_threshold,
)


def test_matrices_are_permutations():
    for size in (4, 6):
        matrix = cluster_matrix(size)
        assert matrix.shape == (size, size)
        assert sorted(matrix.ravel().tolist()) == list(range(size * size))


def test_centre_lowest_corners_highest():
    for size in (4, 6):
        matrix = cluster_matrix(size)
        centre = matrix[size // 2 - 1:size // 2 + 1,
                        size // 2 - 1:size // 2 + 1]
        assert set(centre.ravel().tolist()) == {0, 1, 2, 3}
        corners = [matrix[0, 0], matrix[0, -1], matrix[-1, 0], matrix[-1, -1]]
        assert min(corners) >= size * size - 4


def test_thresholds_in_open_unit_interval():
    t = cluster_thresholds(6)
    assert t.min() > 0.0 and t.max() < 1.0
    assert t.mean() == pytest.approx(0.5)


def test_dot_growth_is_nested():
    # Brightening a constant gray only ever adds white pixels, and the
    # first ones form the central 2x2 of each 4x4 cell.
    previous = np.zeros((16, 16), dtype=np.uint8)
    for level in (0.1, 0.3, 0.5, 0.7, 0.9):
        out = cluster_dot_dither(np.full((16, 16), level), size=4)
        assert (out >= previous).all()
        previous = out
    faint = cluster_dot_dither(np.full((4, 4), 0.2), size=4)
    assert faint[1:3, 1:3].sum() >= 3       # dot starts at the centre
    assert faint[0, 0] == 0 and faint[-1, -1] == 0


def test_output_binary_and_shape():
    image = make_test_image(48, 40)
    out = cluster_dot_dither(image, size=6)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 1}


def test_constant_black_and_white_exact():
    assert cluster_dot_dither(np.zeros((18, 18)), size=6).sum() == 0
    assert cluster_dot_dither(np.ones((18, 18)), size=6).sum() == 18 * 18


def test_constant_gray_fraction_tracks_level():
    for level in (0.25, 0.5, 0.75):
        out = cluster_dot_dither(np.full((24, 24), level), size=4)
        assert out.mean() == pytest.approx(level, abs=0.03)


def test_mean_approximately_preserved():
    image = make_test_image()
    out = cluster_dot_dither(image, size=4)
    assert abs(out.mean() - image.mean()) < 0.02


def test_block_tone_beats_plain_threshold():
    image = make_test_image()
    out = cluster_dot_dither(image, size=4)
    assert block_mean_mse(image, out) < block_mean_mse(
        image, plain_threshold(image))


def test_compare_stats_keys_and_means():
    image = make_test_image()
    stats = compare_cluster_dot(image, size=6)
    assert stats["input_mean"] == pytest.approx(image.mean())
    assert abs(stats["output_mean"] - stats["input_mean"]) < 0.02
    assert stats["output_block_mse"] < stats["threshold_block_mse"]


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = cluster_dot_dither(image)
    assert (image == copy).all()
    assert (first == cluster_dot_dither(image)).all()


def test_invalid_size_rejected():
    with pytest.raises(ValueError):
        cluster_matrix(5)
    with pytest.raises(ValueError):
        cluster_dot_dither(make_test_image(16, 16), size=2)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        cluster_dot_dither(np.zeros(16))
    with pytest.raises(ValueError):
        cluster_dot_dither(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        cluster_dot_dither(np.empty((0, 4)))
    with pytest.raises(ValueError):
        cluster_dot_dither(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        cluster_dot_dither(np.full((8, 8), 2.0))
    with pytest.raises(ValueError):
        cluster_dot_dither(np.full((8, 8), -0.5))
