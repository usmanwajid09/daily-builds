"""Tests for posterize_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from posterize_filter.posterize_filter import (
    apply_posterize,
    make_test_image,
    posterize_curve,
    unique_colour_count,
)


def test_levels_two_thresholds_at_half():
    image = np.array([[[0.0, 0.49, 0.51], [1.0, 0.2, 0.8]]])
    out = apply_posterize(image, levels=2)
    assert out[0, 0] == pytest.approx([0.0, 0.0, 1.0])
    assert out[0, 1] == pytest.approx([1.0, 0.0, 1.0])


def test_levels_four_known_values():
    ramp = np.array([0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.9, 1.0])
    out = posterize_curve(ramp, levels=4)
    assert out == pytest.approx([0.0, 0.0, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 1.0, 1.0])


def test_endpoints_preserved_for_any_levels():
    image = np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]])
    for levels in (2, 3, 5, 16, 256):
        assert np.allclose(apply_posterize(image, levels=levels), image)


def test_output_values_come_from_level_set():
    out = apply_posterize(make_test_image(32, 32), levels=5)
    allowed = np.linspace(0.0, 1.0, 5)
    assert set(np.unique(np.round(out, 12))).issubset(
        set(np.round(allowed, 12)))


def test_unique_colour_count_bounded_by_levels_cubed():
    image = make_test_image(64, 64)
    assert unique_colour_count(image) > 64
    for levels in (2, 3, 4):
        count = unique_colour_count(apply_posterize(image, levels=levels))
        assert 1 < count <= levels ** 3
    assert unique_colour_count(np.zeros((8, 8, 3))) == 1


def test_more_levels_means_closer_to_original():
    image = make_test_image(64, 64)
    errors = [float(np.mean((apply_posterize(image, levels=n) - image) ** 2))
              for n in (2, 4, 8, 32)]
    assert errors == sorted(errors, reverse=True)
    assert np.abs(apply_posterize(image, levels=256) - image).max() <= 1 / 510 + 1e-12


def test_constant_image_stays_uniform():
    out = apply_posterize(np.full((8, 8, 3), 0.42), levels=4)
    assert np.allclose(out, 1 / 3)
    assert np.allclose(apply_posterize(np.full((8, 8, 3), 0.5), levels=3), 0.5)


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_posterize(image, levels=4)
    assert out.dtype == np.uint8 and out.shape == image.shape
    extremes = np.array([[[255, 0, 200]]], dtype=np.uint8)
    assert apply_posterize(extremes, levels=2)[0, 0].tolist() == [255, 0, 255]
    float_out = apply_posterize(make_test_image(32, 32))
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_posterize(image)
    assert (image == copy).all()
    assert (first == apply_posterize(image)).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(4, 64)


def test_invalid_levels_rejected():
    image = make_test_image(16, 16)
    for bad in (0, 1, 257, 2.5, "4", True, None):
        with pytest.raises(ValueError):
            apply_posterize(image, levels=bad)
        with pytest.raises(ValueError):
            posterize_curve(np.array([0.5]), levels=bad)


def test_invalid_curve_values_rejected():
    with pytest.raises(ValueError):
        posterize_curve(np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        posterize_curve(np.array([np.nan]))
    with pytest.raises(ValueError):
        posterize_curve(np.array(["a"]))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_posterize(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_posterize(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_posterize(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_posterize(np.full((8, 8, 3), np.inf))    # non-finite
    with pytest.raises(ValueError):
        apply_posterize(np.full((8, 8, 3), 2.0))       # out of range
    with pytest.raises(ValueError):
        apply_posterize(np.zeros((8, 8, 3), dtype=np.int32))


def test_unique_colour_count_validates_image():
    with pytest.raises(ValueError):
        unique_colour_count(np.zeros((8, 8)))
    two = np.zeros((4, 4, 3))
    two[:2] = 1.0
    assert unique_colour_count(two) == 2
