"""Tests for pointillism_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from pointillism_filter.pointillism_filter import (
    apply_pointillism,
    make_test_image,
    paper_coverage,
    sample_dots,
    to_grayscale,
)


def test_output_shape_and_range():
    out = apply_pointillism(make_test_image(50, 37), dot_spacing=6)
    assert out.shape == (50, 37, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_dot_count_matches_grid():
    centers, colours, radii = sample_dots(make_test_image(64, 48),
                                          dot_spacing=8)
    assert centers.shape == (8 * 6, 2)
    assert colours.shape == (8 * 6, 3)
    assert radii.shape == (8 * 6,)
    # Non-multiple sizes still get a partial row/column of dots.
    centers, _, _ = sample_dots(make_test_image(50, 37), dot_spacing=8)
    assert len(centers) == 7 * 5


def test_no_jitter_gives_regular_grid():
    centers, _, _ = sample_dots(make_test_image(32, 32), dot_spacing=8,
                                jitter=0.0)
    assert centers[0] == pytest.approx([3.5, 3.5])
    assert centers[1] == pytest.approx([3.5, 11.5])
    assert centers[4] == pytest.approx([11.5, 3.5])


def test_seeded_jitter_is_reproducible():
    image = make_test_image(48, 48)
    first = apply_pointillism(image, jitter=0.8, seed=7)
    assert (first == apply_pointillism(image, jitter=0.8, seed=7)).all()
    assert not (first == apply_pointillism(image, jitter=0.8, seed=8)).all()
    # Jitter actually moves centres off the regular grid.
    jittered, _, _ = sample_dots(image, dot_spacing=8, jitter=0.8, seed=7)
    regular, _, _ = sample_dots(image, dot_spacing=8, jitter=0.0)
    assert not np.allclose(jittered, regular)
    assert jittered.min() >= 0.0 and jittered.max() <= 47.0


def test_dot_colour_is_local_mean():
    image = np.zeros((32, 32, 3))
    image[:, 16:] = (1.0, 0.0, 0.0)  # left black, right red
    _, colours, _ = sample_dots(image, dot_spacing=8, jitter=0.0)
    grid = colours.reshape(4, 4, 3)
    assert grid[0, 0] == pytest.approx([0.0, 0.0, 0.0])
    assert grid[0, 3] == pytest.approx([1.0, 0.0, 0.0])
    out = apply_pointillism(image, dot_spacing=8, jitter=0.0)
    assert out[4, 28] == pytest.approx([1.0, 0.0, 0.0])  # dot centre


def test_paper_shows_between_dots():
    solid = np.tile(np.array([0.8, 0.2, 0.2]), (48, 48, 1))
    out = apply_pointillism(solid, dot_spacing=8, jitter=0.0)
    assert out[0, 0] == pytest.approx([1.0, 1.0, 1.0])   # corner = paper
    assert out[4, 4] == pytest.approx([0.8, 0.2, 0.2])   # centre = dot
    assert 0.0 < paper_coverage(out) < 0.6


def test_custom_paper_colour():
    solid = np.zeros((32, 32, 3))
    out = apply_pointillism(solid, dot_spacing=8, jitter=0.0,
                            paper=(0.9, 0.85, 0.7))
    assert out[0, 0] == pytest.approx([0.9, 0.85, 0.7])
    assert paper_coverage(out, paper=(0.9, 0.85, 0.7)) > 0.0
    gray_paper = apply_pointillism(solid, dot_spacing=8, jitter=0.0,
                                   paper=0.5)
    assert gray_paper[0, 0] == pytest.approx([0.5, 0.5, 0.5])


def test_darker_cells_get_bigger_dots():
    _, _, dark_radii = sample_dots(np.zeros((32, 32)), dot_spacing=8)
    _, _, light_radii = sample_dots(np.ones((32, 32)), dot_spacing=8)
    assert dark_radii == pytest.approx(np.full(16, 0.45 * 8))
    assert light_radii == pytest.approx(np.full(16, 0.55 * 0.45 * 8))
    black = apply_pointillism(np.zeros((48, 48)), dot_spacing=8)
    white_dots = apply_pointillism(np.full((48, 48), 0.2), dot_spacing=8,
                                   paper=(1.0, 0.0, 0.0))
    assert paper_coverage(black) < paper_coverage(
        white_dots, paper=(1.0, 0.0, 0.0))


def test_bigger_radius_covers_more_paper():
    image = make_test_image(48, 48)
    small = apply_pointillism(image, dot_spacing=8, radius=1.5, jitter=0.0)
    big = apply_pointillism(image, dot_spacing=8, radius=4.0, jitter=0.0)
    assert paper_coverage(small) > paper_coverage(big)


def test_white_image_stays_white():
    out = apply_pointillism(np.ones((32, 32, 3)), dot_spacing=6)
    assert np.allclose(out, 1.0)
    assert paper_coverage(out) == pytest.approx(1.0)


def test_grayscale_input_gives_rgb_output():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    out = apply_pointillism(gray, dot_spacing=8, jitter=0.0)
    assert out.shape == (32, 32, 3)
    assert np.allclose(out[:, :, 0], out[:, :, 1])
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(out, apply_pointillism(rgb, dot_spacing=8,
                                              jitter=0.0))


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_pointillism(image, dot_spacing=8, jitter=0.0)
    assert out.dtype == np.uint8
    assert out.shape == (32, 32, 3)
    assert (out[0, 0] == [255, 255, 255]).all()  # paper corner


def test_input_not_mutated():
    image = make_test_image(24, 24)
    copy = image.copy()
    apply_pointillism(image)
    assert (image == copy).all()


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
            apply_pointillism(image, dot_spacing=bad)
    for bad in (0.0, 0.1, 100.0, np.nan, "big", True):
        with pytest.raises(ValueError):
            apply_pointillism(image, radius=bad)
    for bad in (-0.1, 1.1, np.nan, "lots", True):
        with pytest.raises(ValueError):
            apply_pointillism(image, jitter=bad)
    for bad in (-1, 1.5, "0", True, None):
        with pytest.raises(ValueError):
            apply_pointillism(image, seed=bad)
    for bad in ((1.0, 0.0), (2.0, 0.0, 0.0), "white", None):
        with pytest.raises(ValueError):
            apply_pointillism(image, paper=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_pointillism(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_pointillism(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_pointillism(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_pointillism(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        apply_pointillism(np.full((8, 8, 3), -0.5))
    with pytest.raises(ValueError):
        apply_pointillism(np.zeros((8, 8), dtype=np.int32))
