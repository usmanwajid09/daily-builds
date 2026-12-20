"""Tests for sketch_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from sketch_filter.sketch_filter import (
    apply_sketch,
    box_blur,
    dark_pixel_fraction,
    make_test_image,
    to_grayscale,
)


def test_flat_tones_become_blank_paper():
    for tone in (0.2, 0.5, 0.9, 1.0):
        out = apply_sketch(np.full((16, 16), tone), radius=3)
        assert np.allclose(out, 1.0)
    # Pure black has nothing to dodge: it stays black.
    assert np.allclose(apply_sketch(np.zeros((16, 16)), radius=3), 0.0)


def test_edge_draws_dark_line_on_darker_side():
    image = np.full((32, 32), 0.8)
    image[:, :16] = 0.2
    out = apply_sketch(image, radius=3)
    assert out[:, 2].mean() == pytest.approx(1.0)     # far from edge: paper
    assert out[:, 29].mean() == pytest.approx(1.0)
    assert out[:, 14:16].min() < 0.7                  # line by the edge
    assert dark_pixel_fraction(out) > 0.0


def test_rgb_input_gives_hxw_output():
    image = make_test_image(32, 40)
    out = apply_sketch(image, radius=3)
    assert out.shape == (32, 40)
    assert out.dtype == np.float64
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.mean() > to_grayscale(image).mean()  # mostly paper


def test_grayscale_input_accepted_and_matches_rgb_grey():
    gray = np.tile(np.linspace(0.1, 0.9, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_sketch(gray, radius=3),
                       apply_sketch(rgb, radius=3))


def test_to_grayscale_known_values():
    image = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    assert to_grayscale(image)[0] == pytest.approx([0.299, 0.587, 0.114])
    gray = np.full((4, 4), 0.3)
    assert np.allclose(to_grayscale(gray), gray)


def test_box_blur_constant_and_impulse():
    assert np.allclose(box_blur(np.full((9, 9), 0.4), radius=2), 0.4)
    impulse = np.zeros((5, 5))
    impulse[2, 2] = 1.0
    blurred = box_blur(impulse, radius=1)
    assert blurred[2, 2] == pytest.approx(1 / 9)
    assert blurred[1, 1] == pytest.approx(1 / 9)
    assert blurred[0, 0] == pytest.approx(0.0)
    assert blurred.sum() == pytest.approx(1.0)


def test_strength_zero_is_blank_and_scales_ink():
    image = make_test_image(32, 32)
    assert np.allclose(apply_sketch(image, strength=0.0), 1.0)
    half = apply_sketch(image, strength=0.5)
    full = apply_sketch(image, strength=1.0)
    assert np.allclose(half, 0.5 + 0.5 * full)
    assert half.mean() > full.mean()


def test_larger_radius_softens_lines():
    image = np.full((32, 32), 0.8)
    image[:, :16] = 0.2
    narrow = apply_sketch(image, radius=1)
    broad = apply_sketch(image, radius=8)
    # The broad blur spreads the darkening over more columns.
    assert (broad < 0.99).sum() > (narrow < 0.99).sum()


def test_dark_pixel_fraction_known():
    sketch = np.ones((10, 10))
    sketch[:3] = 0.0
    assert dark_pixel_fraction(sketch) == pytest.approx(0.3)
    assert dark_pixel_fraction(sketch, threshold=0.0) == pytest.approx(0.0)
    assert dark_pixel_fraction((sketch * 255).astype(np.uint8)) == \
        pytest.approx(0.3)
    with pytest.raises(ValueError):
        dark_pixel_fraction(sketch, threshold=1.5)


def test_uint8_input_gives_uint8_sketch():
    flat = np.full((16, 16), 128, dtype=np.uint8)
    out = apply_sketch(flat, radius=3)
    assert out.dtype == np.uint8 and out.shape == (16, 16)
    assert (out == 255).all()  # flat grey -> blank paper
    rgb = (make_test_image(24, 24) * 255).astype(np.uint8)
    assert apply_sketch(rgb).dtype == np.uint8


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_sketch(image, radius=3)
    assert (image == copy).all()
    assert (first == apply_sketch(image, radius=3)).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_radius_and_strength_rejected():
    image = make_test_image(16, 16)
    for bad in (0, 16, 1.5, "5", True, None):
        with pytest.raises(ValueError):
            apply_sketch(image, radius=bad)
        with pytest.raises(ValueError):
            box_blur(np.zeros((8, 8)), radius=bad)
    for bad in (-0.1, 1.1, np.nan, np.inf, "full", False):
        with pytest.raises(ValueError):
            apply_sketch(image, strength=bad)


def test_invalid_box_blur_input_rejected():
    with pytest.raises(ValueError):
        box_blur(np.zeros((8, 8, 3)))                 # not 2D
    with pytest.raises(ValueError):
        box_blur(np.full((8, 8), 2.0))                # out of range
    with pytest.raises(ValueError):
        box_blur(np.zeros((8, 8), dtype=np.uint8))    # float only
    with pytest.raises(ValueError):
        box_blur(np.empty((0, 4)))                    # empty


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_sketch(np.zeros((16, 16, 4)))           # 4 channels
    with pytest.raises(ValueError):
        apply_sketch(np.zeros((16,)))                 # 1D
    with pytest.raises(ValueError):
        apply_sketch(np.empty((0, 4)))                # empty
    with pytest.raises(ValueError):
        apply_sketch(np.full((8, 8), np.nan))         # non-finite
    with pytest.raises(ValueError):
        apply_sketch(np.full((8, 8, 3), 2.0))         # out of range
    with pytest.raises(ValueError):
        apply_sketch(np.zeros((8, 8), dtype=np.int32))
