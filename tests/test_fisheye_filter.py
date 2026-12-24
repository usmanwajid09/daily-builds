"""Tests for fisheye_filter (identity, geometry, colour, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from fisheye_filter.fisheye_filter import (
    barrel_distort,
    fisheye_filter,
    pincushion_distort,
)


def checkerboard(size=64, square=8):
    yy, xx = np.mgrid[0:size, 0:size]
    return ((xx // square + yy // square) % 2).astype(float)


def test_zero_strength_is_identity():
    img = checkerboard()
    out = fisheye_filter(img, strength=0.0)
    np.testing.assert_array_equal(out, img)
    assert out is not img


def test_shape_range_and_dtype_preserved():
    rng = np.random.default_rng(0)
    for shape in ((40, 30), (40, 30, 1), (40, 30, 3), (40, 30, 4)):
        img = rng.random(shape)
        out = fisheye_filter(img, strength=1.2)
        assert out.shape == shape
        assert out.dtype == np.float64
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_constant_image_stays_constant():
    img = np.full((33, 47, 3), 0.42)
    out = fisheye_filter(img, strength=2.0)
    np.testing.assert_allclose(out, 0.42, atol=1e-12)


def test_center_pixel_unchanged():
    rng = np.random.default_rng(1)
    img = rng.random((65, 65))
    out = fisheye_filter(img, strength=1.5)
    assert out[32, 32] == pytest.approx(img[32, 32])


def test_off_center_pixel_unchanged():
    rng = np.random.default_rng(2)
    img = rng.random((50, 80))
    out = fisheye_filter(img, strength=1.0, center=(10, 40))  # (x, y)
    assert out[40, 10] == pytest.approx(img[40, 10])


def test_symmetric_input_stays_symmetric():
    rng = np.random.default_rng(3)
    quarter = rng.random((33, 33))
    img = quarter + np.fliplr(quarter) + np.flipud(quarter) \
        + np.flip(quarter)
    img /= img.max()
    out = fisheye_filter(img, strength=1.3)
    np.testing.assert_allclose(out, np.fliplr(out), atol=1e-10)
    np.testing.assert_allclose(out, np.flipud(out), atol=1e-10)


def test_feature_pushed_outward_by_centre_magnification():
    img = np.zeros((65, 65))
    img[32, 44] = 1.0  # 12 px right of centre (col 32)
    out = fisheye_filter(img, strength=1.5)
    peak_row, peak_col = np.unravel_index(np.argmax(out), out.shape)
    assert peak_row == 32
    assert peak_col > 44  # magnified centre pushes features outward
    assert out[peak_row, peak_col] > 0.5


def test_stronger_strength_changes_more():
    img = checkerboard()
    gentle = np.abs(fisheye_filter(img, 0.2) - img).mean()
    strong = np.abs(fisheye_filter(img, 2.5) - img).mean()
    assert 0 < gentle < strong


def test_horizontal_ramp_stays_monotonic():
    img = np.tile(np.linspace(0, 1, 65), (65, 1))
    out = fisheye_filter(img, strength=1.5)
    assert np.all(np.diff(out[32]) >= -1e-9)
    # Centre is magnified: the ramp is flatter near the middle than a
    # straight line would be over the same span... check slope instead:
    centre_slope = out[32, 36] - out[32, 28]
    edge_slope = out[32, 64] - out[32, 56]
    assert centre_slope < edge_slope


def test_colour_channels_warped_together():
    grey = checkerboard()
    img = np.stack([grey, grey, grey], axis=-1)
    out = fisheye_filter(img, strength=1.0)
    np.testing.assert_allclose(out[..., 0], out[..., 1])
    np.testing.assert_allclose(out[..., 0], fisheye_filter(grey, 1.0))


def test_pincushion_uses_fill_outside_frame():
    img = np.ones((65, 65))
    out = pincushion_distort(img, strength=0.6, fill=0.0)
    assert out[32, 32] == pytest.approx(1.0)
    # Edge midpoints sample outside the frame; corners stay fixed.
    assert out[0, 32] == 0.0 and out[32, 0] == 0.0
    assert out[0, 0] == pytest.approx(1.0)
    filled = pincushion_distort(img, strength=0.6, fill=0.25)
    assert filled[0, 32] == pytest.approx(0.25)


def test_barrel_and_pincushion_aliases():
    img = checkerboard()
    np.testing.assert_array_equal(barrel_distort(img, 0.8),
                                  fisheye_filter(img, 0.8))
    np.testing.assert_array_equal(pincushion_distort(img, 0.4),
                                  fisheye_filter(img, -0.4))
    with pytest.raises(ValueError):
        barrel_distort(img, -0.5)
    for bad in (-0.1, 1.0, 2.0, "x"):
        with pytest.raises(ValueError):
            pincushion_distort(img, bad)


def test_input_not_modified_and_list_input_accepted():
    img = checkerboard(32, 4)
    snapshot = img.copy()
    fisheye_filter(img, strength=2.0)
    np.testing.assert_array_equal(img, snapshot)
    out = fisheye_filter([[0.0, 0.5], [0.5, 1.0]], strength=0.5)
    assert out.shape == (2, 2)


def test_single_pixel_and_tiny_images():
    np.testing.assert_array_equal(fisheye_filter([[0.7]], 2.0), [[0.7]])
    out = fisheye_filter(np.random.default_rng(4).random((3, 5, 3)), 1.0)
    assert out.shape == (3, 5, 3)


def test_invalid_images_rejected():
    for bad in (None, "img", np.zeros((0, 5)), np.zeros((5, 0)),
                np.zeros((10,)), np.zeros((4, 4, 2)), np.zeros((4, 4, 5)),
                np.zeros((2, 2, 2, 2)), np.full((4, 4), 1.5),
                np.full((4, 4), -0.1), np.full((4, 4), np.nan),
                np.full((4, 4), np.inf), np.array([["a", "b"], ["c", "d"]]),
                np.array([[True, False], [False, True]]),
                np.arange(256).reshape(16, 16)):  # uint8-style, not scaled
        with pytest.raises(ValueError):
            fisheye_filter(bad, strength=0.5)


def test_invalid_parameters_rejected():
    img = checkerboard(32, 4)
    for bad_strength in (-1.0, -2.0, 5.5, float("inf"), float("nan"),
                         "1", True, None):
        with pytest.raises(ValueError):
            fisheye_filter(img, strength=bad_strength)
    for bad_fill in (-0.1, 1.1, "0", None):
        with pytest.raises(ValueError):
            fisheye_filter(img, 0.5, fill=bad_fill)
    for bad_center in ((-1, 5), (32, 5), (5, -1), (5, 32), (5,),
                        "middle", (5, "y"), (float("nan"), 5)):
        with pytest.raises(ValueError):
            fisheye_filter(img, 0.5, center=bad_center)
