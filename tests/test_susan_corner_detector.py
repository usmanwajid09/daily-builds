"""Tests for susan_corner_detector."""
import numpy as np
import pytest

from susan_corner_detector.susan import (
    MASK_OFFSETS,
    detect_corners,
    non_maximum_suppression,
    usan_area,
)


def make_square_image():
    img = np.zeros((60, 60), dtype=np.float64)
    img[15:35, 15:35] = 255.0
    return img


def test_mask_has_37_pixels():
    assert len(MASK_OFFSETS) == 37


def test_usan_flat_image_is_full_mask():
    img = np.full((30, 30), 128.0)
    usan, _ = usan_area(img)
    assert np.all(usan[5:-5, 5:-5] == 37)


def test_usan_corner_smaller_than_edge_smaller_than_flat():
    img = make_square_image()
    usan, _ = usan_area(img)
    assert usan[15, 15] < usan[15, 25] < usan[25, 25] == 37


def test_response_zero_on_uniform_image():
    _, response = usan_area(np.full((30, 30), 200.0))
    assert np.all(response == 0.0)


def test_response_positive_at_corner():
    _, response = usan_area(make_square_image())
    assert response[15, 15] > 0


def test_detect_finds_four_square_corners():
    corners = detect_corners(make_square_image())
    assert len(corners) == 4
    found = {(r, c) for r, c, _ in corners}
    assert found == {(15, 15), (15, 34), (34, 15), (34, 34)}


def test_detect_none_on_uniform_image():
    assert detect_corners(np.full((40, 40), 128.0)) == []


def test_corners_sorted_by_response_descending():
    corners = detect_corners(make_square_image())
    scores = [s for _, _, s in corners]
    assert scores == sorted(scores, reverse=True)


def test_nms_keeps_single_maximum():
    response = np.zeros((11, 11))
    response[5, 5] = 10.0
    response[5, 6] = 8.0
    keep = non_maximum_suppression(response, window_size=5)
    assert keep[5, 5]
    assert not keep[5, 6]
    assert keep.sum() == 1


def test_nms_rejects_non_positive_response():
    keep = non_maximum_suppression(np.zeros((9, 9)), window_size=3)
    assert not keep.any()


def test_nms_even_window_raises():
    with pytest.raises(ValueError):
        non_maximum_suppression(np.zeros((9, 9)), window_size=4)


def test_nms_non_2d_raises():
    with pytest.raises(ValueError):
        non_maximum_suppression(np.zeros(9))


def test_1d_image_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros(30))


def test_3d_image_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros((10, 10, 3)))


def test_empty_image_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros((0, 0)))


def test_tiny_image_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros((5, 5)))


def test_non_positive_brightness_threshold_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros((20, 20)), brightness_threshold=0)


def test_non_positive_geometric_threshold_raises():
    with pytest.raises(ValueError):
        usan_area(np.zeros((20, 20)), geometric_threshold=-1)


def test_nan_image_raises():
    img = np.full((20, 20), 128.0)
    img[3, 3] = np.nan
    with pytest.raises(ValueError):
        usan_area(img)


def test_geometric_threshold_controls_response():
    img = make_square_image()
    _, low = usan_area(img, geometric_threshold=10.0)
    _, high = usan_area(img, geometric_threshold=30.0)
    assert high[15, 15] > low[15, 15]
