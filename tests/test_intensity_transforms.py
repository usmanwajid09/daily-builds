"""Tests for intensity_transforms."""

import numpy as np
import pytest

from intensity_transforms.model import (
    bit_plane,
    bit_planes,
    contrast_stretch,
    gamma_transform,
    log_transform,
    to_uint8,
)
from intensity_transforms.demo import make_test_image


def test_output_shapes_preserved():
    image = make_test_image()
    for out in (log_transform(image), gamma_transform(image, 0.5),
                contrast_stretch(image, 100, 140, 0, 255)):
        assert out.shape == image.shape


def test_log_is_monotone_and_bounded():
    ramp = np.linspace(0, 255, 256).reshape(1, -1)
    out = log_transform(ramp).ravel()
    assert np.all(np.diff(out) >= 0)
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(255.0, abs=1e-9)


def test_log_stretches_dark_values_more():
    ramp = np.linspace(0, 255, 256).reshape(1, -1)
    out = log_transform(ramp).ravel()
    dark_gain = out[50] - out[0]
    bright_gain = out[255] - out[205]
    assert dark_gain > bright_gain


def test_gamma_one_is_identity():
    image = make_test_image()
    assert np.allclose(gamma_transform(image, 1.0), image)


def test_gamma_below_one_brightens_above_one_darkens():
    mid = np.full((4, 4), 128.0)
    assert gamma_transform(mid, 0.5)[0, 0] > 128.0
    assert gamma_transform(mid, 2.0)[0, 0] < 128.0


def test_gamma_zero_or_negative_raises():
    with pytest.raises(ValueError, match="gamma must be positive"):
        gamma_transform(np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError, match="gamma must be positive"):
        gamma_transform(np.zeros((2, 2)), -1.0)


def test_contrast_stretch_maps_endpoints_exactly():
    values = np.array([[90.0, 100.0, 120.0, 140.0, 200.0]])
    out = contrast_stretch(values, 100.0, 140.0, 0.0, 255.0)
    assert out[0, 1] == pytest.approx(0.0)
    assert out[0, 2] == pytest.approx(127.5)
    assert out[0, 3] == pytest.approx(255.0)
    assert out[0, 0] == pytest.approx(0.0)  # below r1, s1 = 0
    assert out[0, 4] == pytest.approx(255.0)  # above r2, s2 = 255
    assert np.all(np.diff(out[0]) >= 0)  # monotone non-decreasing


def test_contrast_stretch_spreads_low_contrast_image():
    image = make_test_image()
    out = contrast_stretch(image, 100.0, 140.0, 0.0, 255.0)
    assert out.min() < 5.0
    assert out.max() > 250.0
    assert out.std() > image.std() * 3


def test_contrast_stretch_bad_ranges_raise():
    image = make_test_image()
    with pytest.raises(ValueError, match="r1 < r2"):
        contrast_stretch(image, 140.0, 100.0)
    with pytest.raises(ValueError, match="r1 < r2"):
        contrast_stretch(image, 100.0, 100.0)
    with pytest.raises(ValueError, match="s1 < s2"):
        contrast_stretch(image, 100.0, 140.0, s1=200.0, s2=100.0)


def test_bit_plane_known_values():
    pixels = np.array([[0, 1, 2, 128, 255]], dtype=float)
    assert bit_plane(pixels, 0)[0].tolist() == [0, 255, 0, 0, 255]
    assert bit_plane(pixels, 1)[0].tolist() == [0, 0, 255, 0, 255]
    assert bit_plane(pixels, 7)[0].tolist() == [0, 0, 0, 255, 255]


def test_bit_planes_reconstruct_image():
    image = make_test_image()
    planes = bit_planes(image)
    assert len(planes) == 8
    rebuilt = sum((planes[k] // 255).astype(int) << k for k in range(8))
    assert np.array_equal(rebuilt, to_uint8(image).astype(int))


def test_bit_plane_bad_index_raises():
    with pytest.raises(ValueError, match="0..7"):
        bit_plane(np.zeros((2, 2)), 8)
    with pytest.raises(ValueError, match="0..7"):
        bit_plane(np.zeros((2, 2)), -1)


def test_non_2d_image_raises():
    with pytest.raises(ValueError, match="2-D"):
        log_transform(np.zeros((3, 3, 3)))


def test_out_of_range_values_raise():
    with pytest.raises(ValueError, match="\\[0, 255\\]"):
        gamma_transform(np.array([[-1.0, 0.0]]), 1.0)
    with pytest.raises(ValueError, match="\\[0, 255\\]"):
        log_transform(np.array([[300.0]]))
