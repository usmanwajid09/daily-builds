import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lab_color_converter.lab_color_converter import (
    delta_e,
    delta_e_cie76,
    lab_to_srgb,
    srgb_to_lab,
)


def px(rgb):
    return np.array([[rgb]], dtype=np.float64)


def test_white_lab():
    assert np.allclose(srgb_to_lab(px([1, 1, 1]))[0, 0], [100, 0, 0], atol=0.05)


def test_black_lab():
    assert np.allclose(srgb_to_lab(px([0, 0, 0]))[0, 0], [0, 0, 0], atol=1e-9)


def test_red_lab_known():
    # Published sRGB red in L*a*b* (D65): ~(53.24, 80.09, 67.20)
    assert np.allclose(srgb_to_lab(px([1, 0, 0]))[0, 0],
                       [53.24, 80.09, 67.20], atol=0.1)


def test_green_blue_lab_known():
    assert np.allclose(srgb_to_lab(px([0, 1, 0]))[0, 0],
                       [87.73, -86.18, 83.18], atol=0.15)
    assert np.allclose(srgb_to_lab(px([0, 0, 1]))[0, 0],
                       [32.30, 79.19, -107.86], atol=0.15)


def test_grey_has_zero_chroma():
    lab = srgb_to_lab(px([0.5, 0.5, 0.5]))[0, 0]
    assert lab[0] == pytest.approx(53.389, abs=0.05)
    assert abs(lab[1]) < 0.05 and abs(lab[2]) < 0.05


def test_lightness_monotonic_in_grey():
    greys = np.array([[[v, v, v] for v in (0.0, 0.25, 0.5, 0.75, 1.0)]])
    lightness = srgb_to_lab(greys)[0, :, 0]
    assert np.all(np.diff(lightness) > 0)


def test_round_trip_random():
    rng = np.random.default_rng(7)
    img = rng.random((32, 48, 3))
    assert np.abs(lab_to_srgb(srgb_to_lab(img)) - img).max() < 1e-5


def test_lab_white_and_black_back():
    assert np.allclose(lab_to_srgb(px([100, 0, 0]))[0, 0], [1, 1, 1], atol=1e-4)
    assert np.allclose(lab_to_srgb(px([0, 0, 0]))[0, 0], [0, 0, 0], atol=1e-9)


def test_delta_e_identity_zero():
    lab = srgb_to_lab(np.random.default_rng(2).random((4, 5, 3)))
    assert np.allclose(delta_e_cie76(lab, lab), 0.0)


def test_delta_e_known_distance():
    a = px([50.0, 0.0, 0.0])
    b = px([53.0, 4.0, 0.0])
    assert delta_e_cie76(a, b)[0, 0] == pytest.approx(5.0)
    assert delta_e(a, b)[0, 0] == pytest.approx(5.0)  # alias


def test_delta_e_near_vs_far_colour():
    red = srgb_to_lab(px([1.0, 0.0, 0.0]))
    near = srgb_to_lab(px([0.95, 0.05, 0.05]))
    green = srgb_to_lab(px([0.0, 1.0, 0.0]))
    assert delta_e_cie76(red, near)[0, 0] < 10
    assert delta_e_cie76(red, green)[0, 0] > 100


def test_delta_e_shape_and_symmetry():
    rng = np.random.default_rng(4)
    a = srgb_to_lab(rng.random((6, 7, 3)))
    b = srgb_to_lab(rng.random((6, 7, 3)))
    assert delta_e_cie76(a, b).shape == (6, 7)
    assert np.allclose(delta_e_cie76(a, b), delta_e_cie76(b, a))


def test_out_of_gamut_lab_clipped():
    out = lab_to_srgb(px([50.0, 120.0, -120.0]))
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="shape"):
        srgb_to_lab(np.zeros((4, 4)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        srgb_to_lab(px([2.0, 0, 0]))
    with pytest.raises(ValueError, match=r"L\*"):
        lab_to_srgb(px([101.0, 0, 0]))
    with pytest.raises(ValueError, match="finite"):
        lab_to_srgb(px([50.0, np.nan, 0]))


def test_delta_e_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        delta_e_cie76(np.zeros((2, 2, 3)), np.zeros((3, 2, 3)))
