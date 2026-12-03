"""Tests for integral_image."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integral_image.integral import (integral_image, box_sum, box_filter,
                                      naive_box_filter, haar_two_rectangle)


def test_integral_image_known_values():
    img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    ii = integral_image(img)
    assert ii.shape == (3, 3)
    assert ii[0, 0] == 0 and ii[2, 2] == 10
    assert ii[1, 1] == 1 and ii[1, 2] == 3 and ii[2, 1] == 4


def test_box_sum_matches_direct_sum():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 10, size=(12, 15))
    ii = integral_image(img)
    assert box_sum(ii, 2, 3, 9, 10) == float(img[3:10, 2:9].sum())
    assert box_sum(ii, 0, 0, 15, 12) == float(img.sum())


def test_box_sum_out_of_bounds():
    ii = integral_image(np.ones((5, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        box_sum(ii, 0, 0, 6, 5)
    with pytest.raises(ValueError):
        box_sum(ii, 3, 0, 2, 5)


def test_box_filter_matches_naive_exactly():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, size=(30, 40)).astype(np.uint8)
    for ksize in (3, 5, 7):
        diff = np.max(np.abs(box_filter(img, ksize) - naive_box_filter(img, ksize)))
        assert diff == 0.0


def test_box_filter_uniform_image():
    img = np.full((10, 10), 77, dtype=np.uint8)
    assert np.allclose(box_filter(img, 5), 77.0)


def test_box_filter_bad_ksize():
    img = np.ones((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        box_filter(img, 4)
    with pytest.raises(ValueError):
        box_filter(img, 0)


def test_haar_bright_left_positive_bright_right_negative():
    from integral_image.demo import (make_bright_left_patch,
                                     make_bright_right_patch)
    left = haar_two_rectangle(integral_image(make_bright_left_patch()), 0, 0, 20, 20)
    right = haar_two_rectangle(integral_image(make_bright_right_patch()), 0, 0, 20, 20)
    assert left > 0
    assert right < 0
    assert left == -right


def test_haar_uniform_patch_is_zero():
    img = np.full((20, 20), 100, dtype=np.uint8)
    assert haar_two_rectangle(integral_image(img), 0, 0, 20, 20) == 0.0


def test_haar_horizontal_split():
    img = np.zeros((20, 20), dtype=np.uint8)
    img[:10, :] = 200  # bright top
    feat = haar_two_rectangle(integral_image(img), 0, 0, 20, 20, vertical=False)
    assert feat > 0


def test_validation_errors():
    with pytest.raises(ValueError):
        integral_image(np.zeros((0, 5)))
    with pytest.raises(ValueError):
        integral_image(np.zeros((5, 5, 3)))
    with pytest.raises(ValueError):
        haar_two_rectangle(integral_image(np.ones((4, 4), dtype=np.uint8)), 0, 0, 3, 4)
