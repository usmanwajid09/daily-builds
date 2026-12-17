import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ycbcr_converter.ycbcr_converter import luma, rgb_to_ycbcr, ycbcr_to_rgb


def px(rgb):
    return np.array([[rgb]], dtype=np.float64)


def test_white_ycbcr():
    assert np.allclose(rgb_to_ycbcr(px([1, 1, 1]))[0, 0], [1, 0.5, 0.5])


def test_black_ycbcr():
    assert np.allclose(rgb_to_ycbcr(px([0, 0, 0]))[0, 0], [0, 0.5, 0.5])


def test_grey_has_neutral_chroma():
    ycbcr = rgb_to_ycbcr(px([0.5, 0.5, 0.5]))[0, 0]
    assert np.allclose(ycbcr, [0.5, 0.5, 0.5])


def test_red_ycbcr_known():
    # BT.601 full-range red: Y=0.299, Cb=0.5-0.168736, Cr=1.0
    assert np.allclose(rgb_to_ycbcr(px([1, 0, 0]))[0, 0],
                       [0.299, 0.331264, 1.0], atol=1e-6)


def test_blue_ycbcr_known():
    # Blue: Y=0.114, Cb=1.0, Cr=0.5-0.081312
    assert np.allclose(rgb_to_ycbcr(px([0, 0, 1]))[0, 0],
                       [0.114, 1.0, 0.418688], atol=1e-6)


def test_green_luma_highest():
    img = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=np.float64)
    y = luma(img)[0]
    assert np.allclose(y, [0.299, 0.587, 0.114])
    assert y[1] > y[0] > y[2]


def test_luma_shape_and_grey():
    img = np.full((3, 7, 3), 0.25)
    assert luma(img).shape == (3, 7)
    assert np.allclose(luma(img), 0.25)


def test_round_trip_random():
    rng = np.random.default_rng(7)
    img = rng.random((32, 48, 3))
    assert np.abs(ycbcr_to_rgb(rgb_to_ycbcr(img)) - img).max() < 1e-5


def test_ycbcr_neutral_back_to_grey():
    assert np.allclose(ycbcr_to_rgb(px([0.5, 0.5, 0.5]))[0, 0], [0.5, 0.5, 0.5])
    assert np.allclose(ycbcr_to_rgb(px([1, 0.5, 0.5]))[0, 0], [1, 1, 1])


def test_channels_stay_in_range():
    rng = np.random.default_rng(9)
    ycbcr = rgb_to_ycbcr(rng.random((20, 20, 3)))
    assert ycbcr.min() >= 0.0 and ycbcr.max() <= 1.0
    rgb = ycbcr_to_rgb(rng.random((20, 20, 3)))
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0  # clipped, never out of range


def test_shape_preserved():
    img = np.random.default_rng(1).random((5, 9, 3))
    assert rgb_to_ycbcr(img).shape == (5, 9, 3)
    assert ycbcr_to_rgb(img).shape == (5, 9, 3)


def test_invalid_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        rgb_to_ycbcr(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        ycbcr_to_rgb(np.zeros((4, 0, 3)))


def test_out_of_range_raises():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rgb_to_ycbcr(px([-0.1, 0, 0]))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ycbcr_to_rgb(px([0.5, 1.5, 0.5]))


def test_non_finite_raises():
    with pytest.raises(ValueError, match="finite"):
        rgb_to_ycbcr(px([np.nan, 0, 0]))
    with pytest.raises(ValueError, match="finite"):
        luma(px([0, np.inf, 0]))
