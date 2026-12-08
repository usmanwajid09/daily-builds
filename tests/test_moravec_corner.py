import numpy as np
import pytest

from moravec_corner.moravec import detect_corners, moravec_response
from moravec_corner.demo import make_test_image


def rect():
    return make_test_image()


def test_flat_image_no_corners():
    assert detect_corners(np.full((30, 30), 100.0)).shape == (0, 3)


def test_response_shape_and_flat_zero():
    r = moravec_response(np.full((20, 25), 7.0))
    assert r.shape == (20, 25) and np.allclose(r, 0)


def test_rectangle_corners_near_vertices():
    corners = detect_corners(rect(), quality_level=0.01, min_distance=8)
    assert len(corners) >= 4
    for vr, vc in [(15, 20), (15, 59), (44, 20), (44, 59)]:
        assert np.hypot(corners[:, 0] - vr, corners[:, 1] - vc).min() <= 3.0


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


def test_edge_response_much_lower_than_corner():
    img = np.zeros((40, 40)); img[:, 20:] = 255.0
    assert moravec_response(img).max() < 0.05 * moravec_response(rect()).max()


def test_four_directions_also_finds_corners():
    assert len(detect_corners(rect(), directions=4, min_distance=8)) >= 4


def test_rgb_input_matches_gray():
    gray = rect()
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(moravec_response(rgb), moravec_response(gray))


def test_response_nonnegative():
    rng = np.random.default_rng(0)
    assert (moravec_response(rng.uniform(0, 255, (30, 30))) >= 0).all()


@pytest.mark.parametrize("kwargs", [
    {"max_corners": 0}, {"quality_level": 0}, {"quality_level": 2},
    {"min_distance": -1}, {"window_size": 2}, {"directions": 6},
    {"directions": "8"},
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        detect_corners(rect(), **kwargs)


@pytest.mark.parametrize("bad", [np.zeros((5,)), np.zeros((10, 10, 4)),
                                 np.full((10, 10), np.inf), "nope", None,
                                 np.zeros((4, 4))])
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        detect_corners(bad)
