"""Tests for kaleidoscope_filter."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from kaleidoscope_filter.kaleidoscope_filter import (apply_kaleidoscope,
                                                     fold_angles,
                                                     make_test_image)


def test_rgb_shape_and_range_preserved():
    img = make_test_image(65)
    out = apply_kaleidoscope(img, segments=8)
    assert out.shape == img.shape
    assert out.dtype == np.float64
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_grayscale_stays_grayscale():
    img = np.random.default_rng(0).random((41, 41))
    out = apply_kaleidoscope(img, segments=6)
    assert out.shape == (41, 41)


def test_uint8_in_uint8_out():
    img = (make_test_image(33) * 255).astype(np.uint8)
    out = apply_kaleidoscope(img, segments=8)
    assert out.dtype == np.uint8 and out.shape == img.shape
    gray = np.arange(33 * 33, dtype=np.uint8).reshape(33, 33)
    assert apply_kaleidoscope(gray, segments=4).dtype == np.uint8


def test_constant_image_unchanged():
    img = np.full((31, 47, 3), 0.42)
    assert np.allclose(apply_kaleidoscope(img, segments=10), 0.42)
    gray = np.full((31, 31), 200, dtype=np.uint8)
    assert np.all(apply_kaleidoscope(gray, segments=5) == 200)


def test_centre_pixel_preserved():
    img = make_test_image(65)
    out = apply_kaleidoscope(img, segments=8)
    assert np.allclose(out[32, 32], img[32, 32])


def test_mirror_symmetry_top_bottom():
    img = make_test_image(65)
    for segments in (4, 6, 8, 12):
        out = apply_kaleidoscope(img, segments=segments)
        assert np.allclose(out, np.flipud(out), atol=1e-9)


def test_output_pixels_come_from_source():
    img = make_test_image(49)
    out = apply_kaleidoscope(img, segments=8)
    source = {tuple(px) for px in img.reshape(-1, 3)}
    assert all(tuple(px) in source for px in out.reshape(-1, 3))


def test_more_segments_changes_output():
    img = make_test_image(65)
    assert not np.allclose(apply_kaleidoscope(img, segments=4),
                           apply_kaleidoscope(img, segments=8))


def test_rotation_changes_sampled_wedge():
    img = make_test_image(65)
    assert not np.allclose(apply_kaleidoscope(img, segments=8),
                           apply_kaleidoscope(img, segments=8,
                                              rotation_degrees=20))


def test_custom_center():
    img = make_test_image(65)
    out = apply_kaleidoscope(img, segments=8, center=(20, 20))
    assert out.shape == img.shape
    assert np.allclose(out[20, 20], img[20, 20])


def test_fold_angles_range_and_reflection():
    sector = 2 * math.pi / 8
    folded = fold_angles(np.linspace(-4 * math.pi, 4 * math.pi, 501), 8)
    assert folded.min() >= 0.0 and folded.max() <= sector + 1e-12
    # Angles mirrored across a sector boundary fold to the same value.
    assert fold_angles(np.array([sector - 0.1]), 8)[0] == pytest.approx(
        fold_angles(np.array([sector + 0.1]), 8)[0])
    assert fold_angles(np.array([-0.1]), 8)[0] == pytest.approx(0.1)


def test_segments_validation():
    img = make_test_image(33)
    for bad in (0, 1, 65, -4, 2.5, "8", True, None):
        with pytest.raises(ValueError):
            apply_kaleidoscope(img, segments=bad)


def test_image_validation():
    for bad in (np.zeros((10,)), np.zeros((10, 10, 4)),
                np.zeros((1, 10)), np.zeros((10, 10), dtype=int),
                np.full((10, 10), 1.5), np.full((10, 10), -0.1),
                np.full((10, 10), np.nan), np.full((10, 10), np.inf)):
        with pytest.raises(ValueError):
            apply_kaleidoscope(bad, segments=8)


def test_center_and_rotation_validation():
    img = make_test_image(33)
    for bad_center in ((33, 0), (-1, 5), (5,), "middle", (True, 5)):
        with pytest.raises(ValueError):
            apply_kaleidoscope(img, center=bad_center)
    for bad_rotation in ("90", math.nan, math.inf, True):
        with pytest.raises(ValueError):
            apply_kaleidoscope(img, rotation_degrees=bad_rotation)


def test_make_test_image():
    img = make_test_image(65)
    assert img.shape == (65, 65, 3)
    assert 0.0 <= img.min() and img.max() <= 1.0
    with pytest.raises(ValueError):
        make_test_image(4)
