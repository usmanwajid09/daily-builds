"""Tests for pop_art_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from pop_art_filter.pop_art_filter import (
    PALETTES,
    apply_pop_art,
    luminance_bands,
    make_test_image,
    pop_art_grid,
    resolve_palette,
    to_grayscale,
    unique_colours,
)


def test_output_shape_and_range():
    out = apply_pop_art(make_test_image(50, 37))
    assert out.shape == (50, 37, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_at_most_levels_colours():
    image = make_test_image(64, 64)
    for levels in (2, 4, 6, 8):
        assert unique_colours(apply_pop_art(image, levels=levels)) <= levels
    ramp = np.tile(np.linspace(0.0, 1.0, 64), (16, 1))
    assert unique_colours(apply_pop_art(ramp, levels=6)) == 6


def test_black_and_white_take_palette_endpoints():
    colours = resolve_palette("warhol", levels=4)
    assert np.allclose(apply_pop_art(np.zeros((8, 8))), colours[0])
    assert np.allclose(apply_pop_art(np.ones((8, 8))), colours[-1])
    assert colours[0] == pytest.approx(PALETTES["warhol"][0])
    assert colours[-1] == pytest.approx(PALETTES["warhol"][-1])


def test_luminance_bands_boundaries():
    gray = np.array([[0.0, 0.24, 0.25, 0.49, 0.5, 0.99, 1.0]])
    assert luminance_bands(gray, levels=4)[0].tolist() == \
        [0, 0, 1, 1, 2, 3, 3]
    # Pure green is brighter than pure red, which beats pure blue.
    rgb = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    bands = luminance_bands(rgb, levels=10)[0]
    assert bands[1] > bands[0] > bands[2]


def test_band_colours_come_from_palette():
    custom = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
              (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
    gray = np.array([[0.1, 0.4, 0.6, 0.9]])
    out = apply_pop_art(gray, levels=4, palette=custom)
    assert out[0].tolist() == [list(c) for c in custom]
    # Interpolated palettes still land on the exact endpoints.
    resolved = resolve_palette(custom, levels=7)
    assert resolved.shape == (7, 3)
    assert resolved[0] == pytest.approx(custom[0])
    assert resolved[-1] == pytest.approx(custom[-1])


def test_each_named_palette_differs():
    image = make_test_image(32, 32)
    renders = [apply_pop_art(image, palette=name) for name in PALETTES]
    for i in range(len(renders)):
        for j in range(i + 1, len(renders)):
            assert not np.allclose(renders[i], renders[j])


def test_grid_is_2x2_panels():
    image = make_test_image(24, 20)
    grid = pop_art_grid(image, levels=4)
    assert grid.shape == (48, 40, 3)
    # Each quadrant is that palette's single-panel rendering.
    assert np.allclose(grid[:24, :20],
                       apply_pop_art(image, palette="warhol"))
    assert np.allclose(grid[:24, 20:],
                       apply_pop_art(image, palette="electric"))
    assert np.allclose(grid[24:, :20],
                       apply_pop_art(image, palette="sunset"))
    assert np.allclose(grid[24:, 20:],
                       apply_pop_art(image, palette="acid"))
    assert unique_colours(grid) <= 16


def test_grid_custom_palettes():
    image = np.tile(np.linspace(0.0, 1.0, 16), (16, 1))
    grid = pop_art_grid(image, levels=2,
                        palettes=["warhol", "warhol", "acid", "acid"])
    assert np.allclose(grid[:16, :16], grid[:16, 16:])
    assert not np.allclose(grid[:16, :16], grid[16:, :16])


def test_more_levels_more_detail():
    ramp = np.tile(np.linspace(0.0, 1.0, 128), (8, 1))
    counts = [unique_colours(apply_pop_art(ramp, levels=levels))
              for levels in (2, 4, 8, 16)]
    assert counts == [2, 4, 8, 16]


def test_grayscale_matches_rgb_grey():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_pop_art(gray), apply_pop_art(rgb))


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_pop_art(image)
    assert out.dtype == np.uint8
    assert out.shape == (32, 32, 3)
    grid = pop_art_grid(image)
    assert grid.dtype == np.uint8 and grid.shape == (64, 64, 3)
    black = apply_pop_art(np.zeros((8, 8), dtype=np.uint8))
    expected = np.round(np.array(PALETTES["warhol"][0]) * 255)
    assert (black[0, 0] == expected).all()


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_pop_art(image)
    assert (image == copy).all()
    assert (first == apply_pop_art(image)).all()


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
    for bad in (0, 1, 17, 2.5, "4", True, None):
        with pytest.raises(ValueError):
            apply_pop_art(image, levels=bad)
    for bad in ("marilyn", "", 42, None, [(0.0, 0.0, 0.0)],
                [(0.0, 0.0), (1.0, 1.0)], [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                [(0.0, 0.0, 0.0), (np.nan, 0.0, 0.0)]):
        with pytest.raises(ValueError):
            apply_pop_art(image, palette=bad)
    for bad in ("warhol", ["warhol"] * 3, ["warhol"] * 5, 42, None):
        if bad is None:
            continue  # None means the default four palettes
        with pytest.raises(ValueError):
            pop_art_grid(image, palettes=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_pop_art(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_pop_art(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_pop_art(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_pop_art(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        apply_pop_art(np.full((8, 8, 3), 1.5))
    with pytest.raises(ValueError):
        apply_pop_art(np.zeros((8, 8), dtype=np.int32))
