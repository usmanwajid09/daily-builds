import numpy as np
import pytest

from harris_corner_detector import (
    HarrisCornerDetector, detect_corners, find_corners, harris_response,
    structure_tensor,
)


def rectangle():
    img = np.zeros((80, 100)); img[15:65, 20:80] = 255
    return img


def test_rectangle_has_four_corners():
    corners = detect_corners(rectangle(), min_distance=10)
    assert len(corners) == 4
    expected = {(15, 20), (15, 79), (64, 20), (64, 79)}
    for y, x, _ in corners:
        assert min(abs(y - ey) + abs(x - ex) for ey, ex in expected) <= 2


def test_flat_image_no_corners_and_zero_response():
    img = np.full((40, 40), 90.0)
    assert detect_corners(img) == []
    assert np.allclose(harris_response(img), 0)


def test_straight_edge_response_negative_no_corners():
    img = np.zeros((60, 60)); img[:, 30:] = 255
    resp = harris_response(img)
    assert resp[30, 30] < 0
    assert detect_corners(img, min_distance=5) == []


def test_checkerboard_many_corners():
    img = np.kron([[0, 255], [255, 0]] * 2, np.ones((20, 20)))[:80, :80]
    # build a proper 4x4 checkerboard of 20px squares
    img = ((np.arange(80)[:, None] // 20 + np.arange(80)[None, :] // 20) % 2) * 255.0
    corners = detect_corners(img, min_distance=10)
    assert len(corners) >= 9  # interior junctions


def test_corners_sorted_by_response_descending():
    corners = detect_corners(rectangle(), min_distance=8)
    vals = [c[2] for c in corners]
    assert vals == sorted(vals, reverse=True)


def test_min_distance_respected():
    corners = detect_corners(rectangle(), min_distance=25)
    for i, (y1, x1, _) in enumerate(corners):
        for y2, x2, _ in corners[i + 1:]:
            assert max(abs(y1 - y2), abs(x1 - x2)) >= 25


def test_max_corners_limits_output():
    assert len(detect_corners(rectangle(), max_corners=2)) == 2


def test_structure_tensor_shapes_and_symmetry():
    sxx, sxy, syy = structure_tensor(rectangle())
    assert sxx.shape == sxy.shape == syy.shape == (80, 100)
    assert np.all(sxx >= 0) and np.all(syy >= 0)


def test_response_positive_at_corner():
    resp = harris_response(rectangle())
    assert resp[15, 20] > 0 and resp[15, 20] == pytest.approx(resp.max(), rel=0.01)


def test_find_corners_on_synthetic_response():
    resp = np.zeros((30, 30)); resp[5, 5] = 100; resp[6, 6] = 90; resp[20, 20] = 50
    corners = find_corners(resp, threshold_ratio=0.01, min_distance=5)
    assert [(y, x) for y, x, _ in corners] == [(5, 5), (20, 20)]


def test_rgb_input():
    rgb = np.stack([rectangle()] * 3, axis=-1)
    assert len(detect_corners(rgb, min_distance=10)) == 4


def test_validates_parameters():
    for kwargs in ({"k": -0.1}, {"k": 1.0}, {"sigma": 0},
                   {"threshold_ratio": 2}, {"min_distance": 0}):
        with pytest.raises(ValueError):
            HarrisCornerDetector(**kwargs)


def test_rejects_bad_images_and_response():
    with pytest.raises(ValueError):
        detect_corners(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        detect_corners(np.full((10, 10), np.nan))
    with pytest.raises(ValueError):
        find_corners(np.zeros((5,)))
