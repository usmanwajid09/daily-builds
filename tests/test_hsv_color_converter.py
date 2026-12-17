import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hsv_color_converter.hsv_color_converter import hsv_to_rgb, rgb_to_hsv, shift_hue


def px(rgb):
    return np.array([[rgb]], dtype=np.float64)


def test_red_hue_zero():
    assert np.allclose(rgb_to_hsv(px([1, 0, 0]))[0, 0], [0, 1, 1])


def test_green_hue_120():
    assert np.allclose(rgb_to_hsv(px([0, 1, 0]))[0, 0], [120, 1, 1])


def test_blue_hue_240():
    assert np.allclose(rgb_to_hsv(px([0, 0, 1]))[0, 0], [240, 1, 1])


def test_yellow_cyan_magenta_hues():
    img = np.array([[[1, 1, 0], [0, 1, 1], [1, 0, 1]]], dtype=np.float64)
    assert np.allclose(rgb_to_hsv(img)[0, :, 0], [60, 180, 300])


def test_white_black_grey_achromatic():
    img = np.array([[[1, 1, 1], [0, 0, 0], [0.5, 0.5, 0.5]]], dtype=np.float64)
    hsv = rgb_to_hsv(img)
    assert np.allclose(hsv[0, :, 0], 0)
    assert np.allclose(hsv[0, :, 1], 0)
    assert np.allclose(hsv[0, :, 2], [1, 0, 0.5])


def test_orange_hue_and_partial_saturation():
    hsv = rgb_to_hsv(px([1.0, 0.5, 0.0]))[0, 0]
    assert hsv[0] == pytest.approx(30.0)
    hsv2 = rgb_to_hsv(px([0.75, 0.25, 0.25]))[0, 0]
    assert hsv2[1] == pytest.approx(2 / 3)
    assert hsv2[2] == pytest.approx(0.75)


def test_hsv_to_rgb_known():
    assert np.allclose(hsv_to_rgb(px([120, 1, 1]))[0, 0], [0, 1, 0])
    assert np.allclose(hsv_to_rgb(px([30, 1, 1]))[0, 0], [1, 0.5, 0])
    assert np.allclose(hsv_to_rgb(px([0, 0, 0.5]))[0, 0], [0.5, 0.5, 0.5])


def test_hue_360_wraps_to_red():
    assert np.allclose(hsv_to_rgb(px([360, 1, 1]))[0, 0], [1, 0, 0])


def test_round_trip_random_exact():
    rng = np.random.default_rng(7)
    img = rng.random((32, 48, 3))
    assert np.abs(hsv_to_rgb(rgb_to_hsv(img)) - img).max() < 1e-12


def test_round_trip_hsv_random():
    rng = np.random.default_rng(3)
    hsv = np.stack(
        [rng.random((20, 20)) * 360, rng.random((20, 20)), rng.random((20, 20))],
        axis=2,
    )
    back = rgb_to_hsv(hsv_to_rgb(hsv))
    # Hue is meaningless at S=0/V=0; random draws avoid that almost surely.
    assert np.abs(back[..., 1:] - hsv[..., 1:]).max() < 1e-9
    hue_err = np.abs((back[..., 0] - hsv[..., 0] + 180) % 360 - 180)
    assert hue_err.max() < 1e-6


def test_shape_preserved_and_ranges():
    img = np.random.default_rng(1).random((5, 9, 3))
    hsv = rgb_to_hsv(img)
    assert hsv.shape == (5, 9, 3)
    assert hsv[..., 0].min() >= 0 and hsv[..., 0].max() < 360
    assert hsv[..., 1:].min() >= 0 and hsv[..., 1:].max() <= 1


def test_shift_hue_rotates_primaries():
    assert np.allclose(shift_hue(px([1, 0, 0]), 120)[0, 0], [0, 1, 0])
    assert np.allclose(shift_hue(px([1, 0, 0]), -120)[0, 0], [0, 0, 1])
    assert np.allclose(shift_hue(px([1, 0, 0]), 360)[0, 0], [1, 0, 0])
    grey = px([0.4, 0.4, 0.4])
    assert np.allclose(shift_hue(grey, 90), grey)


def test_invalid_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        rgb_to_hsv(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="shape"):
        hsv_to_rgb(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        rgb_to_hsv(np.zeros((0, 4, 3)))


def test_out_of_range_raises():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rgb_to_hsv(px([1.5, 0, 0]))
    with pytest.raises(ValueError, match="hue"):
        hsv_to_rgb(px([361, 1, 1]))
    with pytest.raises(ValueError, match="saturation"):
        hsv_to_rgb(px([0, 1.2, 1]))


def test_non_finite_and_bad_shift_raise():
    with pytest.raises(ValueError, match="finite"):
        rgb_to_hsv(px([np.nan, 0, 0]))
    with pytest.raises(ValueError, match="finite"):
        shift_hue(px([1, 0, 0]), np.inf)
