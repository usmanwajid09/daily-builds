"""Tests for joint_upscaling_filter."""

import numpy as np
import pytest

from joint_upscaling_filter import (
    joint_bilateral_upsample,
    mean_squared_error,
    nearest_neighbour_upsample,
)
from joint_upscaling_filter.demo import make_demo_data


def test_output_shape_grayscale():
    low = np.random.default_rng(0).random((8, 6))
    guide = np.random.default_rng(1).random((32, 24))
    out = joint_bilateral_upsample(low, guide, factor=4)
    assert out.shape == (32, 24)


def test_flat_low_res_stays_flat_despite_guide():
    low = np.full((8, 8), 0.35)
    guide = np.random.default_rng(0).random((24, 24))
    out = joint_bilateral_upsample(low, guide, factor=3)
    assert np.allclose(out, 0.35)


def test_guide_edge_beats_nearest_neighbour():
    low, guide, truth = make_demo_data()
    up = joint_bilateral_upsample(low, guide, factor=4, sigma_range=0.05)
    nearest = nearest_neighbour_upsample(low, factor=4)
    assert mean_squared_error(up, truth) < mean_squared_error(nearest, truth)


def test_edge_lands_at_guide_location():
    low, guide, _ = make_demo_data()
    up = joint_bilateral_upsample(low, guide, factor=4, sigma_range=0.05)
    # Column 33 is left of the guide edge (34): still the dark value,
    # even though its low-res block straddles the edge.
    assert up[:, 33].mean() == pytest.approx(0.2, abs=0.05)
    assert up[:, 40].mean() > 0.7


def test_output_within_low_res_value_range():
    rng = np.random.default_rng(2)
    low = 0.3 + 0.4 * rng.random((10, 10))
    guide = rng.random((20, 20))
    out = joint_bilateral_upsample(low, guide, factor=2)
    assert out.min() >= low.min() - 1e-9
    assert out.max() <= low.max() + 1e-9


def test_rgb_low_res_with_grayscale_guide():
    low = np.random.default_rng(0).random((6, 6, 3))
    guide = np.random.default_rng(1).random((12, 12))
    out = joint_bilateral_upsample(low, guide, factor=2)
    assert out.shape == (12, 12, 3)


def test_grayscale_low_res_with_rgb_guide():
    low = np.random.default_rng(0).random((6, 6))
    guide = np.random.default_rng(1).random((18, 18, 3))
    out = joint_bilateral_upsample(low, guide, factor=3)
    assert out.shape == (18, 18)


def test_constant_guide_smooths_between_blocks():
    low = np.zeros((4, 8))
    low[:, 4:] = 1.0
    guide = np.full((16, 32), 0.5)
    out = joint_bilateral_upsample(low, guide, factor=4)
    row = out[8]
    # With no guide edge the transition is gradual, not a blocky jump.
    assert 0.05 < row[15] < row[16] < 0.95
    assert np.all(np.diff(row) >= -1e-9)


def test_nearest_neighbour_upsample_blocks():
    low = np.array([[0.0, 1.0], [0.5, 0.25]])
    out = nearest_neighbour_upsample(low, factor=2)
    assert out.shape == (4, 4)
    assert np.allclose(out[:2, :2], 0.0)
    assert np.allclose(out[2:, 2:], 0.25)


def test_mean_squared_error_helper():
    a = np.zeros((3, 3))
    b = np.full((3, 3), 0.5)
    assert mean_squared_error(a, a) == 0.0
    assert mean_squared_error(a, b) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        mean_squared_error(a, np.zeros((2, 2)))


def test_guide_shape_mismatch_rejected():
    low = np.zeros((8, 8))
    with pytest.raises(ValueError):
        joint_bilateral_upsample(low, np.zeros((30, 32)), factor=4)
    with pytest.raises(ValueError):
        joint_bilateral_upsample(low, np.zeros((32, 32)), factor=3)


def test_invalid_factor():
    low, guide = np.zeros((4, 4)), np.zeros((8, 8))
    for factor in [1, 0, -2, 2.0, "2", True]:
        with pytest.raises(ValueError):
            joint_bilateral_upsample(low, guide, factor=factor)


def test_invalid_sigmas_and_window():
    low, guide = np.zeros((4, 4)), np.zeros((8, 8))
    for kwargs in [{"sigma_space": 0.0}, {"sigma_range": -0.1},
                   {"sigma_range": np.inf}, {"window_radius": 0},
                   {"window_radius": 1.5}]:
        with pytest.raises(ValueError):
            joint_bilateral_upsample(low, guide, factor=2, **kwargs)


def test_invalid_images():
    guide = np.zeros((8, 8))
    for low in [np.zeros((4,)), np.zeros((4, 4, 2)),
                np.full((4, 4), 1.5), np.full((4, 4), np.nan)]:
        with pytest.raises(ValueError):
            joint_bilateral_upsample(low, guide, factor=2)
    with pytest.raises(ValueError):
        joint_bilateral_upsample(np.zeros((4, 4)),
                                 np.full((8, 8), -0.5), factor=2)
