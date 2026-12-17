import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cmyk_color_converter.cmyk_color_converter import (
    cmyk_to_rgb,
    rgb_to_cmyk,
    total_ink_coverage,
)


def px(rgb):
    return np.array([[rgb]], dtype=np.float64)


def test_white_no_ink():
    assert np.allclose(rgb_to_cmyk(px([1, 1, 1]))[0, 0], [0, 0, 0, 0])


def test_black_all_key():
    assert np.allclose(rgb_to_cmyk(px([0, 0, 0]))[0, 0], [0, 0, 0, 1])


def test_red_cmyk():
    assert np.allclose(rgb_to_cmyk(px([1, 0, 0]))[0, 0], [0, 1, 1, 0])


def test_cyan_green_blue_cmyk():
    assert np.allclose(rgb_to_cmyk(px([0, 1, 1]))[0, 0], [1, 0, 0, 0])
    assert np.allclose(rgb_to_cmyk(px([0, 1, 0]))[0, 0], [1, 0, 1, 0])
    assert np.allclose(rgb_to_cmyk(px([0, 0, 1]))[0, 0], [1, 1, 0, 0])


def test_grey_is_pure_key_plate():
    assert np.allclose(rgb_to_cmyk(px([0.5, 0.5, 0.5]))[0, 0], [0, 0, 0, 0.5])
    assert np.allclose(rgb_to_cmyk(px([0.25, 0.25, 0.25]))[0, 0], [0, 0, 0, 0.75])


def test_key_extraction_known_colour():
    # RGB (0.2, 0.4, 0.6): K=0.4, C=(0.8-0.4)/0.6=2/3, M=1/3, Y=0
    cmyk = rgb_to_cmyk(px([0.2, 0.4, 0.6]))[0, 0]
    assert np.allclose(cmyk, [2 / 3, 1 / 3, 0.0, 0.4])


def test_at_least_one_cmy_channel_zero():
    # K extraction means the strongest RGB channel needs no CMY ink.
    rng = np.random.default_rng(11)
    cmyk = rgb_to_cmyk(rng.random((20, 20, 3)))
    assert np.allclose(cmyk[..., :3].min(axis=2), 0.0)


def test_round_trip_random_exact():
    rng = np.random.default_rng(7)
    img = rng.random((32, 48, 3))
    assert np.abs(cmyk_to_rgb(rgb_to_cmyk(img)) - img).max() < 1e-12


def test_cmyk_to_rgb_known():
    assert np.allclose(cmyk_to_rgb(px([0, 1, 1, 0]))[0, 0], [1, 0, 0])
    assert np.allclose(cmyk_to_rgb(px([0, 0, 0, 1]))[0, 0], [0, 0, 0])
    assert np.allclose(cmyk_to_rgb(px([1, 1, 1, 1]))[0, 0], [0, 0, 0])


def test_shapes():
    img = np.random.default_rng(1).random((5, 9, 3))
    cmyk = rgb_to_cmyk(img)
    assert cmyk.shape == (5, 9, 4)
    assert cmyk_to_rgb(cmyk).shape == (5, 9, 3)


def test_total_ink_coverage():
    assert total_ink_coverage(rgb_to_cmyk(px([1, 1, 1]))) == pytest.approx(0.0)
    assert total_ink_coverage(rgb_to_cmyk(px([0, 0, 0]))) == pytest.approx(1.0)
    assert total_ink_coverage(px([1, 1, 1, 1])) == pytest.approx(4.0)
    img = np.array([[[0, 0, 0, 0], [1, 1, 1, 1]]], dtype=np.float64)
    assert total_ink_coverage(img) == pytest.approx(2.0)


def test_channels_in_range():
    rng = np.random.default_rng(13)
    cmyk = rgb_to_cmyk(rng.random((20, 20, 3)))
    assert cmyk.min() >= 0.0 and cmyk.max() <= 1.0


def test_invalid_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        rgb_to_cmyk(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="shape"):
        cmyk_to_rgb(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError, match="non-empty"):
        rgb_to_cmyk(np.zeros((0, 4, 3)))


def test_out_of_range_and_non_finite_raise():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rgb_to_cmyk(px([1.2, 0, 0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cmyk_to_rgb(px([0, 0, 0, -0.1]))
    with pytest.raises(ValueError, match="finite"):
        total_ink_coverage(px([0, np.nan, 0, 0]))
