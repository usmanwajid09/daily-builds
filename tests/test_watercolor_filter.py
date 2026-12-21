"""Tests for watercolor_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from watercolor_filter.watercolor_filter import (
    apply_watercolor,
    make_test_image,
    quantize_colors,
    unique_colour_count,
)


def test_reduces_unique_colours():
    image = make_test_image(64, 64)
    out = apply_watercolor(image, levels=7)
    assert unique_colour_count(out) < unique_colour_count(image) / 4


def test_fewer_levels_fewer_colours():
    image = make_test_image(48, 48)
    few = apply_watercolor(image, levels=3, edge_strength=0.0, texture=0.0)
    many = apply_watercolor(image, levels=16, edge_strength=0.0, texture=0.0)
    assert unique_colour_count(few) < unique_colour_count(many)
    assert unique_colour_count(few) <= 3 ** 3


def test_mean_preserved_roughly():
    image = make_test_image(64, 64)
    out = apply_watercolor(image)
    assert out.mean() == pytest.approx(image.mean(), abs=0.05)


def test_flat_image_stays_nearly_flat():
    out = apply_watercolor(np.full((32, 32, 3), 0.5))
    assert out.mean() == pytest.approx(0.5, abs=0.05)
    assert out.std() < 0.05
    exact = apply_watercolor(np.full((32, 32, 3), 0.5),
                             texture=0.0, edge_strength=0.0)
    assert np.allclose(exact, 0.5)  # 0.5 is a level when levels=7


def test_shape_and_range_preserved():
    image = make_test_image(37, 50)
    out = apply_watercolor(image)
    assert out.shape == image.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    gray = image[:, :, 0]
    assert apply_watercolor(gray).shape == gray.shape


def test_edge_darkening_darkens_edges():
    image = np.full((32, 32, 3), 0.8)
    image[:, :16] = 0.3
    plain = apply_watercolor(image, edge_strength=0.0, texture=0.0)
    edged = apply_watercolor(image, edge_strength=0.6, texture=0.0)
    assert edged.mean() < plain.mean()
    # Far from the edge the two agree.
    assert np.allclose(edged[:, 2], plain[:, 2])
    assert edged[:, 15].mean() < plain[:, 15].mean()


def test_smoothing_flattens_noise_but_keeps_step():
    rng = np.random.default_rng(0)
    noisy = np.clip(0.5 + rng.normal(0, 0.05, (32, 32)), 0, 1)
    out = apply_watercolor(noisy, iterations=8, texture=0.0,
                           edge_strength=0.0)
    assert out.std() < noisy.std()
    step = np.full((32, 32), 0.85)
    step[:, :16] = 0.15
    painted = apply_watercolor(step, texture=0.0, edge_strength=0.0)
    assert painted[:, 4].mean() < 0.3    # dark side stays dark
    assert painted[:, 27].mean() > 0.7   # light side stays light


def test_quantize_colors_snaps_to_levels():
    image = np.array([[0.0, 0.24, 0.26, 0.74, 1.0]])
    out = quantize_colors(image, levels=5)  # levels 0, .25, .5, .75, 1
    assert out[0] == pytest.approx([0.0, 0.25, 0.25, 0.75, 1.0])
    assert unique_colour_count(quantize_colors(make_test_image(32, 32),
                                               levels=4)) <= 64


def test_deterministic_with_seed():
    image = make_test_image(32, 32)
    assert np.array_equal(apply_watercolor(image, seed=3),
                          apply_watercolor(image, seed=3))
    # Texture changes the grain but not the overall tone.
    other = apply_watercolor(image, seed=4)
    assert other.mean() == pytest.approx(
        apply_watercolor(image, seed=3).mean(), abs=0.02)


def test_zero_iterations_and_no_extras_is_quantisation():
    image = make_test_image(24, 24)
    out = apply_watercolor(image, iterations=0, levels=6,
                           edge_strength=0.0, texture=0.0)
    assert np.allclose(out, quantize_colors(image, levels=6))


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_watercolor(image)
    assert out.dtype == np.uint8 and out.shape == image.shape


def test_input_not_mutated():
    image = make_test_image(24, 24)
    copy = image.copy()
    apply_watercolor(image)
    assert (image == copy).all()


def test_make_test_image_and_unique_count():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert unique_colour_count(np.zeros((8, 8, 3))) == 1
    assert unique_colour_count(np.array([[0.0, 0.5], [0.5, 1.0]])) == 3
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for kwargs in ({"iterations": -1}, {"iterations": 51},
                   {"iterations": 1.5}, {"levels": 1}, {"levels": 257},
                   {"sigma_color": 0.0}, {"sigma_color": -0.1},
                   {"edge_strength": -0.1}, {"edge_strength": 1.1},
                   {"texture": -0.01}, {"texture": 0.5},
                   {"seed": -1}, {"seed": "0"}, {"levels": True}):
        with pytest.raises(ValueError):
            apply_watercolor(image, **kwargs)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_watercolor(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_watercolor(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_watercolor(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_watercolor(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        apply_watercolor(np.full((8, 8, 3), 2.0))
    with pytest.raises(ValueError):
        apply_watercolor(np.zeros((8, 8), dtype=np.int32))
