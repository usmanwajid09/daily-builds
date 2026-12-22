"""Tests for stained_glass_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from stained_glass_filter.stained_glass_filter import (
    apply_stained_glass,
    lead_mask,
    make_test_image,
    unique_colour_count,
    voronoi_labels,
)


def test_reduces_unique_colours():
    image = make_test_image(64, 64)
    out = apply_stained_glass(image, n_cells=60, seed=0)
    assert unique_colour_count(out) <= 61  # 60 panes + lead colour
    assert unique_colour_count(out) < unique_colour_count(image) / 10


def test_more_cells_more_colours_and_closer():
    image = make_test_image(64, 64)
    # lead_width=0 isolates the panes: with lead, more cells also
    # means more dark leading, which can raise the MSE on its own.
    few = apply_stained_glass(image, n_cells=15, seed=0, lead_width=0)
    many = apply_stained_glass(image, n_cells=200, seed=0, lead_width=0)
    assert unique_colour_count(many) > unique_colour_count(few)
    assert np.mean((many - image) ** 2) < np.mean((few - image) ** 2)


def test_single_cell_is_mean_colour_no_lead():
    image = make_test_image(32, 40)
    out = apply_stained_glass(image, n_cells=1)
    assert np.allclose(out, image.mean(axis=(0, 1)))
    assert unique_colour_count(out) == 1


def test_deterministic_with_seed():
    image = make_test_image(48, 48)
    first = apply_stained_glass(image, n_cells=40, seed=7)
    assert np.array_equal(first, apply_stained_glass(image, n_cells=40,
                                                     seed=7))
    assert not np.array_equal(first, apply_stained_glass(image, n_cells=40,
                                                         seed=8))


def test_voronoi_labels_cover_all_pixels():
    labels = voronoi_labels((40, 50), n_cells=30, seed=1)
    assert labels.shape == (40, 50)
    assert labels.min() >= 0 and labels.max() < 30
    assert len(np.unique(labels)) > 20  # most seeds win some pixels
    assert np.array_equal(labels, voronoi_labels((40, 50), n_cells=30,
                                                 seed=1))


def test_lead_lines_are_dark_and_on_borders():
    image = make_test_image(64, 64)
    out = apply_stained_glass(image, n_cells=60, seed=0, lead_value=0.05)
    labels = voronoi_labels((64, 64), n_cells=60, seed=0)
    mask = lead_mask(labels)
    assert mask.any() and not mask.all()
    assert np.allclose(out[mask], 0.05)


def test_lead_width_zero_and_thickening():
    labels = voronoi_labels((64, 64), n_cells=60, seed=0)
    assert not lead_mask(labels, lead_width=0).any()
    thin = lead_mask(labels, lead_width=1)
    thick = lead_mask(labels, lead_width=3)
    assert thick.sum() > thin.sum()
    assert (thick | thin).sum() == thick.sum()  # thin is a subset


def test_no_lead_means_only_pane_colours():
    image = make_test_image(48, 48)
    out = apply_stained_glass(image, n_cells=25, seed=2, lead_width=0)
    assert unique_colour_count(out) <= 25
    # Without lead, the mean is preserved exactly (cell means).
    assert out.mean() == pytest.approx(image.mean(), abs=1e-9)


def test_flat_image_stays_flat_apart_from_lead():
    flat = np.full((32, 32, 3), (0.2, 0.5, 0.8))
    out = apply_stained_glass(flat, n_cells=20, seed=0, lead_width=0)
    assert np.allclose(out, flat)
    with_lead = apply_stained_glass(flat, n_cells=20, seed=0)
    assert unique_colour_count(with_lead) == 2  # pane colour + lead


def test_shape_and_range_preserved_rgb_and_gray():
    image = make_test_image(37, 50)
    out = apply_stained_glass(image, n_cells=40)
    assert out.shape == image.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    gray = image[:, :, 0]
    gray_out = apply_stained_glass(gray, n_cells=40)
    assert gray_out.shape == gray.shape
    assert unique_colour_count(gray_out) <= 41


def test_mean_roughly_preserved_with_lead():
    image = make_test_image(128, 128)
    out = apply_stained_glass(image, n_cells=60, seed=0)
    assert out.mean() == pytest.approx(image.mean(), abs=0.06)


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_stained_glass(image, n_cells=30)
    assert out.dtype == np.uint8 and out.shape == image.shape


def test_input_not_mutated():
    image = make_test_image(24, 24)
    copy = image.copy()
    apply_stained_glass(image, n_cells=20)
    assert (image == copy).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for kwargs in ({"n_cells": 0}, {"n_cells": 16 * 16 + 1},
                   {"n_cells": 2.5}, {"n_cells": True},
                   {"seed": -1}, {"seed": 1.5}, {"seed": "0"},
                   {"lead_width": -1}, {"lead_width": 9},
                   {"lead_value": -0.1}, {"lead_value": 1.1},
                   {"lead_value": np.nan}):
        with pytest.raises(ValueError):
            apply_stained_glass(image, **kwargs)
    with pytest.raises(ValueError):
        voronoi_labels((0, 10))
    with pytest.raises(ValueError):
        lead_mask(np.zeros((8, 8, 3), dtype=int))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_stained_glass(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_stained_glass(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_stained_glass(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_stained_glass(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        apply_stained_glass(np.full((8, 8, 3), -0.5))
    with pytest.raises(ValueError):
        apply_stained_glass(np.zeros((8, 8), dtype=np.int32))
