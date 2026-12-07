"""Tests for ordered_dithering (Bayer ordered dithering)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ordered_dithering import bayer_matrix, ordered_dither


def test_bayer_2x2_values():
    expected = (np.array([[0, 2], [3, 1]]) + 0.5) / 4
    assert np.allclose(bayer_matrix(2), expected)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_bayer_thresholds_are_evenly_spaced(size):
    matrix = bayer_matrix(size)
    assert matrix.shape == (size, size)
    assert np.allclose(np.sort(matrix.ravel()),
                       (np.arange(size * size) + 0.5) / (size * size))


def test_mid_grey_becomes_half_black_half_white():
    img = np.full((64, 64), 0.5)
    out = ordered_dither(img, matrix_size=4, levels=2)
    assert set(np.unique(out)) == {0.0, 1.0}
    assert out.mean() == pytest.approx(0.5, abs=0.02)


def test_black_and_white_unchanged():
    img = np.zeros((16, 16), dtype=np.uint8)
    img[:, 8:] = 255
    assert np.array_equal(ordered_dither(img, 4, 2), img)


def test_gradient_mean_preserved():
    gradient = np.tile(np.linspace(0, 255, 128), (128, 1)).round().astype(np.uint8)
    for size in (2, 4, 8):
        out = ordered_dither(gradient, matrix_size=size, levels=2)
        assert out.mean() == pytest.approx(gradient.mean(), abs=3)


def test_levels_4_output_values():
    img = np.tile(np.linspace(0, 1, 128), (128, 1))
    out = ordered_dither(img, matrix_size=4, levels=4)
    assert set(np.unique(out)) <= {0.0, 1 / 3, 2 / 3, 1.0}
    assert len(np.unique(out)) == 4


def test_colour_image_dithered_per_channel():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)
    out = ordered_dither(img, matrix_size=8, levels=2)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 255}


def test_non_multiple_of_matrix_size():
    img = np.full((30, 50), 128, dtype=np.uint8)
    out = ordered_dither(img, matrix_size=8, levels=2)
    assert out.shape == (30, 50)


def test_uint8_and_float_inputs_agree():
    img = np.full((16, 16), 128, dtype=np.uint8)
    from_uint8 = ordered_dither(img, 4, 2)
    from_float = ordered_dither(img.astype(np.float64) / 255, 4, 2)
    assert np.array_equal(from_uint8, np.round(from_float * 255).astype(np.uint8))


@pytest.mark.parametrize(
    "call",
    [
        lambda: bayer_matrix(3),
        lambda: bayer_matrix(0),
        lambda: ordered_dither(np.zeros((8, 8)), matrix_size=5),
        lambda: ordered_dither(np.zeros((8, 8)), levels=1),
        lambda: ordered_dither(np.zeros((8, 8, 4))),
        lambda: ordered_dither(np.zeros((0, 8))),
        lambda: ordered_dither(np.full((8, 8), 2.0)),
        lambda: ordered_dither(np.full((8, 8), np.nan)),
    ],
)
def test_validation_errors(call):
    with pytest.raises(ValueError):
        call()
