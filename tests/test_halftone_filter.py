"""Tests for halftone_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from halftone_filter.halftone_filter import (
    apply_halftone,
    cell_darkness,
    dot_radius,
    ink_coverage,
    make_test_image,
    to_grayscale,
)


def test_output_is_binary():
    out = apply_halftone(make_test_image(48, 48), cell_size=6)
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_white_stays_white_and_black_is_nearly_all_ink():
    assert np.allclose(apply_halftone(np.ones((32, 32)), cell_size=8), 1.0)
    black = apply_halftone(np.zeros((64, 64)), cell_size=8)
    assert ink_coverage(black) > 0.9  # only cell corners stay paper


def test_flat_tone_mean_preserved_approximately():
    for tone in (0.75, 0.5, 0.25):
        # Larger cells discretise the dot area more finely.
        out = apply_halftone(np.full((64, 64), tone), cell_size=16)
        assert out.mean() == pytest.approx(tone, abs=0.05)


def test_darker_tone_means_more_ink():
    coverages = [ink_coverage(apply_halftone(np.full((64, 64), tone),
                                               cell_size=8))
                 for tone in (0.9, 0.7, 0.5, 0.3, 0.1)]
    assert coverages == sorted(coverages)
    assert coverages[0] < 0.2 < coverages[-1]


def test_dot_radius_area_formula():
    for darkness in (0.0, 0.25, 0.5, 1.0):
        r = dot_radius(darkness, cell_size=10)
        assert np.pi * r ** 2 / 100 == pytest.approx(darkness)
    assert dot_radius(0.0) == 0.0
    assert dot_radius(0.5, cell_size=8) > dot_radius(0.5, cell_size=4)


def test_dot_is_centred_in_cell():
    out = apply_halftone(np.full((16, 16), 0.5), cell_size=16)
    assert out[8, 8] == 0.0        # centre is ink
    assert out[0, 0] == 1.0        # corner is paper
    assert out[0, 15] == 1.0 and out[15, 0] == 1.0


def test_cell_darkness_grid():
    gray = np.zeros((16, 24))
    gray[:, 12:] = 1.0
    darkness = cell_darkness(gray, cell_size=8)
    assert darkness.shape == (2, 3)
    assert darkness[0, 0] == pytest.approx(1.0)
    assert darkness[0, 2] == pytest.approx(0.0)
    assert darkness[0, 1] == pytest.approx(0.5)


def test_non_multiple_size_handled():
    out = apply_halftone(make_test_image(50, 37), cell_size=8)
    assert out.shape == (50, 37)
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_rgb_input_gives_hxw_output():
    image = make_test_image(32, 40)
    out = apply_halftone(image, cell_size=5)
    assert out.shape == (32, 40)
    assert out.mean() == pytest.approx(to_grayscale(image).mean(), abs=0.08)


def test_grayscale_matches_rgb_grey():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_halftone(gray), apply_halftone(rgb))


def test_uint8_input_gives_binary_uint8():
    out = apply_halftone(np.full((32, 32), 128, dtype=np.uint8), cell_size=8)
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 255}
    assert ink_coverage(out) == pytest.approx(0.5, abs=0.05)


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_halftone(image)
    assert (image == copy).all()
    assert (first == apply_halftone(image)).all()


def test_to_grayscale_and_make_test_image():
    image = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    assert to_grayscale(image)[0] == pytest.approx([0.299, 0.587, 0.114])
    test = make_test_image(24, 40)
    assert test.shape == (24, 40, 3)
    assert test.min() >= 0.0 and test.max() <= 1.0
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for bad in (0, 1, 65, 2.5, "6", True, None):
        with pytest.raises(ValueError):
            apply_halftone(image, cell_size=bad)
    for bad in (-0.1, 1.1, np.nan, "dark", True):
        with pytest.raises(ValueError):
            dot_radius(bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_halftone(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_halftone(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_halftone(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_halftone(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        apply_halftone(np.full((8, 8, 3), -0.5))
    with pytest.raises(ValueError):
        apply_halftone(np.zeros((8, 8), dtype=np.int32))
    with pytest.raises(ValueError):
        ink_coverage(np.zeros((8, 8, 3)))
