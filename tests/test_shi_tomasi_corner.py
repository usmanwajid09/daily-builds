import numpy as np
import pytest

from shi_tomasi_corner.shi_tomasi import corner_response, detect_corners, sobel_gradients
from shi_tomasi_corner.demo import make_test_image


def rect():
    return make_test_image()


def test_flat_image_no_corners():
    assert detect_corners(np.full((30, 30), 100.0)).shape == (0, 3)


def test_response_shape_and_flat_zero():
    r = corner_response(np.full((20, 25), 7.0))
    assert r.shape == (20, 25) and np.allclose(r, 0)


def test_rectangle_corners_near_vertices():
    corners = detect_corners(rect(), quality_level=0.01, min_distance=8)
    assert len(corners) >= 4
    for vr, vc in [(15, 20), (15, 59), (44, 20), (44, 59)]:
        dists = np.hypot(corners[:, 0] - vr, corners[:, 1] - vc)
        assert dists.min() <= 3.0


def test_scores_sorted_descending():
    c = detect_corners(rect(), min_distance=3)
    assert np.all(np.diff(c[:, 2]) <= 0)


def test_max_corners_respected():
    assert len(detect_corners(rect(), max_corners=2, min_distance=1)) == 2


def test_min_distance_enforced():
    c = detect_corners(rect(), min_distance=10)
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            assert np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1]) >= 10 - 1e-9


def test_edge_response_lower_than_corner():
    img = np.zeros((40, 40)); img[:, 20:] = 255.0  # straight edge, no corner
    edge_peak = corner_response(img).max()
    corner_peak = corner_response(rect()).max()
    assert edge_peak < 0.05 * corner_peak


def test_rgb_input_matches_gray():
    gray = rect()
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(corner_response(rgb), corner_response(gray))


def test_sobel_constant_zero():
    gx, gy = sobel_gradients(np.full((10, 10), 50.0))
    assert np.all(gx == 0) and np.all(gy == 0)


def test_higher_quality_fewer_or_equal():
    lo = detect_corners(rect(), quality_level=0.001, min_distance=2)
    hi = detect_corners(rect(), quality_level=0.5, min_distance=2)
    assert len(hi) <= len(lo)


@pytest.mark.parametrize("kwargs", [
    {"max_corners": 0}, {"max_corners": 1.5}, {"quality_level": 0},
    {"quality_level": 1.5}, {"quality_level": "x"}, {"min_distance": -1},
    {"block_size": 2}, {"block_size": 0},
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        detect_corners(rect(), **kwargs)


@pytest.mark.parametrize("bad", [np.zeros((5,)), np.zeros((10, 10, 4)),
                                 np.full((10, 10), np.nan), "nope", None,
                                 np.zeros((2, 2))])
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        detect_corners(bad)
