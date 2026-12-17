import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xyz_color_converter.xyz_color_converter import (
    D65_WHITE,
    linear_to_srgb,
    srgb_to_linear,
    srgb_to_xyz,
    xyz_to_srgb,
)


def px(rgb):
    return np.array([[rgb]], dtype=np.float64)


def test_white_is_d65_white_point():
    assert np.allclose(srgb_to_xyz(px([1, 1, 1]))[0, 0], D65_WHITE, atol=1e-4)


def test_black_is_origin():
    assert np.allclose(srgb_to_xyz(px([0, 0, 0]))[0, 0], [0, 0, 0])


def test_red_xyz_known():
    # Published sRGB red in XYZ (D65): ~(0.4124, 0.2126, 0.0193)
    assert np.allclose(srgb_to_xyz(px([1, 0, 0]))[0, 0],
                       [0.4124, 0.2126, 0.0193], atol=1e-3)


def test_green_and_blue_xyz_known():
    assert np.allclose(srgb_to_xyz(px([0, 1, 0]))[0, 0],
                       [0.3576, 0.7152, 0.1192], atol=1e-3)
    assert np.allclose(srgb_to_xyz(px([0, 0, 1]))[0, 0],
                       [0.1805, 0.0722, 0.9503], atol=1e-3)


def test_grey_is_scaled_white_point():
    xyz = srgb_to_xyz(px([0.5, 0.5, 0.5]))[0, 0]
    ratios = xyz / D65_WHITE
    assert np.allclose(ratios, ratios[0], atol=1e-4)  # same chromaticity as white
    assert 0.20 < xyz[1] < 0.22  # linearised 0.5 sRGB ~ 0.214


def test_gamma_linearisation_known_values():
    assert srgb_to_linear(px([0.5, 0.5, 0.5]))[0, 0, 0] == pytest.approx(0.2140, abs=1e-3)
    assert srgb_to_linear(px([0.04045, 0, 0]))[0, 0, 0] == pytest.approx(0.04045 / 12.92)
    assert srgb_to_linear(px([1, 1, 1]))[0, 0, 0] == pytest.approx(1.0)


def test_gamma_round_trip():
    rng = np.random.default_rng(5)
    img = rng.random((16, 16, 3))
    assert np.abs(linear_to_srgb(srgb_to_linear(img)) - img).max() < 1e-12


def test_round_trip_random():
    rng = np.random.default_rng(7)
    img = rng.random((32, 48, 3))
    assert np.abs(xyz_to_srgb(srgb_to_xyz(img)) - img).max() < 1e-5


def test_xyz_white_back_to_white():
    assert np.allclose(xyz_to_srgb(px(D65_WHITE))[0, 0], [1, 1, 1], atol=1e-4)


def test_out_of_gamut_xyz_clipped():
    out = xyz_to_srgb(px([0.0, 0.5, 0.0]))  # pure Y: not a real sRGB colour
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_shape_preserved_and_y_ordering():
    img = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=np.float64)
    xyz = srgb_to_xyz(img)
    assert xyz.shape == (1, 3, 3)
    # Green contributes most luminance, blue least.
    assert xyz[0, 1, 1] > xyz[0, 0, 1] > xyz[0, 2, 1]


def test_invalid_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        srgb_to_xyz(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        xyz_to_srgb(np.zeros((0, 4, 3)))


def test_out_of_range_raises():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        srgb_to_xyz(px([1.1, 0, 0]))
    with pytest.raises(ValueError, match="non-negative"):
        xyz_to_srgb(px([-0.1, 0.5, 0.5]))
    with pytest.raises(ValueError, match="exceed"):
        xyz_to_srgb(px([3.0, 0.5, 0.5]))


def test_non_finite_raises():
    with pytest.raises(ValueError, match="finite"):
        srgb_to_xyz(px([np.inf, 0, 0]))
    with pytest.raises(ValueError, match="finite"):
        linear_to_srgb(px([np.nan, 0, 0]))
