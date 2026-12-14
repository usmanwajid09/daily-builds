"""Tests for kuwahara_filter."""

import numpy as np
import pytest

from kuwahara_filter import (
    flat_region_std,
    kuwahara_filter,
    quadrant_means_and_variances,
)
from kuwahara_filter.demo import make_test_image


def test_flat_image_unchanged():
    image = np.full((12, 15), 0.4)
    assert np.allclose(kuwahara_filter(image, radius=2), 0.4)


def test_flat_rgb_unchanged():
    image = np.zeros((8, 9, 3))
    image[:] = [0.1, 0.5, 0.9]
    out = kuwahara_filter(image, radius=3)
    assert out.shape == image.shape
    assert np.allclose(out, image)


def test_step_edge_preserved():
    image = np.full((20, 40), 0.2)
    image[:, 20:] = 0.8
    out = kuwahara_filter(image, radius=2)
    # Columns either side of the edge keep their side's value exactly:
    # the lowest-variance quadrant never crosses a clean step.
    assert np.allclose(out[:, 19], 0.2)
    assert np.allclose(out[:, 20], 0.8)


def test_noise_reduced_in_flat_region():
    image = make_test_image()
    out = kuwahara_filter(image, radius=2)
    assert out[:, :25].std() < 0.6 * image[:, :25].std()
    assert abs(out[:, :25].mean() - 0.2) < 0.02


def test_output_range_and_input_not_modified():
    image = make_test_image()
    original = image.copy()
    out = kuwahara_filter(image, radius=4)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.array_equal(image, original)


def test_larger_radius_flattens_more():
    image = make_test_image()
    small = kuwahara_filter(image, radius=1)
    large = kuwahara_filter(image, radius=4)
    assert large[:, :25].std() < small[:, :25].std()


def test_quadrant_stats_shapes_grayscale_and_rgb():
    means, variances = quadrant_means_and_variances(np.zeros((6, 7)), 2)
    assert means.shape == (4, 6, 7)
    assert variances.shape == (4, 6, 7)
    means, variances = quadrant_means_and_variances(np.zeros((6, 7, 3)), 2)
    assert means.shape == (4, 6, 7, 3)
    assert variances.shape == (4, 6, 7)


def test_quadrant_variance_zero_on_flat():
    _, variances = quadrant_means_and_variances(np.full((6, 6), 0.3), 2)
    assert np.allclose(variances, 0.0)


def test_picks_low_variance_quadrant():
    # Only the top-left quadrant around the centre is flat (0.25);
    # everything else is bright, so the centre must become 0.25.
    image = np.full((9, 9), 0.9)
    image[:5, :5] = 0.25
    out = kuwahara_filter(image, radius=2)
    assert out[4, 4] == pytest.approx(0.25)


def test_flat_region_std_helper():
    image = np.array([[0.0, 1.0], [0.0, 1.0]])
    mask = np.array([[True, True], [False, False]])
    assert flat_region_std(image, mask) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        flat_region_std(image, np.zeros((3, 3), dtype=bool))
    with pytest.raises(ValueError):
        flat_region_std(image, np.zeros((2, 2), dtype=bool))


def test_invalid_radius():
    for radius in [0, -1, 1.5, "2", True]:
        with pytest.raises(ValueError):
            kuwahara_filter(np.zeros((5, 5)), radius=radius)


def test_invalid_image():
    bad = [
        np.zeros((5,)),                 # 1-D
        np.zeros((5, 5, 2)),            # wrong channel count
        np.zeros((0, 5)),               # empty
        np.full((5, 5), 1.5),           # above [0, 1]
        np.full((5, 5), -0.1),          # below [0, 1]
        np.full((5, 5), np.nan),        # non-finite
    ]
    for image in bad:
        with pytest.raises(ValueError):
            kuwahara_filter(image, radius=2)


def test_rgb_step_edge_preserved():
    image = np.zeros((10, 20, 3))
    image[:, :10] = [0.8, 0.2, 0.2]
    image[:, 10:] = [0.2, 0.2, 0.8]
    out = kuwahara_filter(image, radius=2)
    assert np.allclose(out[:, 9], [0.8, 0.2, 0.2])
    assert np.allclose(out[:, 10], [0.2, 0.2, 0.8])


def test_deterministic():
    image = make_test_image()
    assert np.array_equal(kuwahara_filter(image, 2),
                          kuwahara_filter(image, 2))
