"""Tests for clahe_equalization (contrast, clipping, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from clahe_equalization.clahe_equalization import (
    clahe,
    clipped_histogram,
    histogram_equalization,
)


def washed_out():
    rng = np.random.default_rng(3)
    img = 0.35 + 0.25 * np.linspace(0, 1, 64)[None, :].repeat(64, axis=0)
    img[24:40, 24:40] -= 0.06
    return np.clip(img + rng.normal(0, 0.005, img.shape), 0, 1)


def test_shape_range_and_dtype_preserved():
    img = washed_out()
    out = clahe(img, tile_grid=(8, 8), clip_limit=2.0)
    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.dtype == float


def test_clahe_increases_contrast_of_washed_out_image():
    # Texture squeezed into [0.45, 0.55]: CLAHE spreads it back out.
    img = 0.45 + 0.1 * np.random.default_rng(0).random((128, 128))
    out = clahe(img, tile_grid=(8, 8), clip_limit=2.0)
    assert out.std() > img.std() * 1.5
    assert out.max() - out.min() > img.max() - img.min()
    # On a smooth washed-out gradient the global range is preserved
    # but local contrast (neighbour differences) still grows.
    gradient = washed_out()
    enhanced = clahe(gradient, tile_grid=(8, 8), clip_limit=2.0)
    local = lambda a: np.abs(np.diff(a, axis=1)).mean()
    assert local(enhanced) > local(gradient) * 1.3


def test_global_equalization_stretches_to_full_range():
    img = 0.4 + 0.2 * np.linspace(0, 1, 32)[None, :].repeat(32, axis=0)
    out = histogram_equalization(img)
    assert out.min() == pytest.approx(0.0, abs=0.02)
    assert out.max() == pytest.approx(1.0, abs=0.02)
    assert out.std() > img.std()


def test_single_tile_huge_clip_matches_global():
    img = washed_out()
    out = clahe(img, tile_grid=(1, 1), clip_limit=1e6)
    assert np.allclose(out, histogram_equalization(img), atol=1e-9)


def test_constant_image_stays_roughly_constant():
    for value in (0.2, 0.5, 0.8):
        out = clahe(np.full((32, 32), value), tile_grid=(4, 4))
        assert out.std() < 0.01
        assert out.mean() == pytest.approx(value, abs=0.06)


def test_clipped_histogram_preserves_total_and_caps_bins():
    values = np.concatenate([np.full(900, 0.5),
                             np.linspace(0, 1, 100)])
    hist = clipped_histogram(values, nbins=10, clip_limit=2.0)
    assert hist.sum() == pytest.approx(1000)
    assert hist.max() <= 2.0 * 1000 / 10 + 1e-6
    unclipped = clipped_histogram(values, nbins=10, clip_limit=1e6)
    assert unclipped.max() > 900  # the spike survives without clipping


def test_lower_clip_limit_is_gentler():
    img = washed_out()
    gentle = clahe(img, tile_grid=(8, 8), clip_limit=1.0)
    aggressive = clahe(img, tile_grid=(8, 8), clip_limit=40.0)
    assert gentle.std() < aggressive.std()


def test_local_detail_enhanced_in_dark_and_bright_halves():
    img = np.empty((64, 64))
    checker = (np.indices((64, 32)).sum(axis=0) % 2) * 0.1
    img[:, :32] = 0.10 + checker          # dark half: 0.10 / 0.20
    img[:, 32:] = 0.80 + checker          # bright half: 0.80 / 0.90
    out = clahe(img, tile_grid=(4, 4), clip_limit=40.0)
    for half in (slice(8, 24), slice(40, 56)):
        dark = out[8:56, half][img[8:56, half] < img[8:56, half].mean()]
        bright = out[8:56, half][img[8:56, half] > img[8:56, half].mean()]
        # Original separation is 0.1 in both halves; CLAHE widens it.
        assert bright.mean() - dark.mean() > 0.15


def test_no_hard_tile_borders():
    img = 0.3 + 0.4 * np.linspace(0, 1, 64)[None, :].repeat(64, axis=0)
    out = clahe(img, tile_grid=(8, 8), clip_limit=2.0)
    # Bilinear blending: neighbouring pixels never jump abruptly.
    assert np.abs(np.diff(out, axis=1)).max() < 0.15
    assert np.abs(np.diff(out, axis=0)).max() < 0.15


def test_tile_grid_int_equals_pair_and_small_nbins():
    img = washed_out()
    assert np.allclose(clahe(img, tile_grid=4), clahe(img, tile_grid=(4, 4)))
    out = clahe(img, tile_grid=(2, 2), nbins=16)
    assert out.shape == img.shape and out.max() <= 1.0


def test_input_not_mutated_and_deterministic():
    img = washed_out()
    original = img.copy()
    a = clahe(img)
    b = clahe(img)
    assert np.array_equal(img, original)
    assert np.array_equal(a, b)


def test_invalid_image():
    for bad in (np.zeros((4, 4, 3)), np.zeros(10), np.empty((0, 4)),
                np.full((4, 4), 1.5), np.full((4, 4), -0.1),
                np.array([[np.nan]]), np.array([[np.inf]]), "image"):
        with pytest.raises(ValueError):
            clahe(bad)
    with pytest.raises(ValueError):
        histogram_equalization(np.zeros((2, 2, 2)))


def test_invalid_tile_grid():
    img = washed_out()
    for bad in ((0, 4), (4, 0), (65, 4), (4, 100), (4,), "8", (2.5, 2),
                (True, 2), None):
        with pytest.raises(ValueError):
            clahe(img, tile_grid=bad)


def test_invalid_clip_and_nbins():
    img = washed_out()
    for bad in (0, -1, "x", None, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            clahe(img, clip_limit=bad)
    for bad in (0, 1, 257, 2.5, "256", True):
        with pytest.raises(ValueError):
            clahe(img, nbins=bad)


def test_clipped_histogram_validation():
    with pytest.raises(ValueError):
        clipped_histogram([])
    with pytest.raises(ValueError):
        clipped_histogram([0.5, 1.5])
    with pytest.raises(ValueError):
        clipped_histogram([0.5], clip_limit=0)
