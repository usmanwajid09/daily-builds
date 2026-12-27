import numpy as np
import pytest
from distance_transform_chamfer.distance_transform_chamfer import (
    chamfer_distance_transform, distance_stats, thickest_point)

def test_background_zero():
    b = np.zeros((5, 5), bool); b[2, 2] = True
    d = chamfer_distance_transform(b)
    assert d[0, 0] == 0 and d[2, 2] == pytest.approx(1.0)

def test_square_centre_distance():
    b = np.zeros((11, 11), bool); b[2:9, 2:9] = True
    d = chamfer_distance_transform(b)
    assert d[5, 5] == pytest.approx(4.0)  # 4 steps to background

def test_diagonal_weight():
    b = np.ones((5, 5), bool); b[0, 0] = False
    d = chamfer_distance_transform(b)
    assert d[1, 1] == pytest.approx(np.sqrt(2))
    assert d[0, 1] == pytest.approx(1.0)

def test_all_background():
    d = chamfer_distance_transform(np.zeros((4, 6), bool))
    assert np.all(d == 0)

def test_no_background_raises():
    with pytest.raises(ValueError):
        chamfer_distance_transform(np.ones((4, 4), bool))

def test_uint8_input():
    b = np.zeros((7, 7), np.uint8); b[2:5, 2:5] = 255
    assert chamfer_distance_transform(b)[3, 3] == pytest.approx(2.0)

def test_custom_weights():
    b = np.ones((3, 3), bool); b[0, 0] = False
    d = chamfer_distance_transform(b, orthogonal=2.0, diagonal=3.0)
    assert d[1, 1] == pytest.approx(3.0) and d[0, 1] == pytest.approx(2.0)

def test_invalid_weights():
    b = np.zeros((3, 3), bool)
    with pytest.raises(ValueError): chamfer_distance_transform(b, orthogonal=0)
    with pytest.raises(ValueError): chamfer_distance_transform(b, diagonal=-1)

def test_invalid_shape():
    with pytest.raises(ValueError): chamfer_distance_transform(np.zeros((3, 3, 3)))
    with pytest.raises(ValueError): chamfer_distance_transform(np.zeros((0, 3)))

def test_stats():
    b = np.zeros((11, 11), bool); b[2:9, 2:9] = True
    s = distance_stats(b)
    assert s["foreground_pixels"] == 49
    assert s["max_distance"] == pytest.approx(4.0)
    assert s["max_location"] == (5, 5)
    assert 0 < s["mean_distance"] < 4.0

def test_stats_empty_foreground():
    s = distance_stats(np.zeros((4, 4), bool))
    assert s["foreground_pixels"] == 0 and s["max_location"] is None

def test_thickest_point_disk():
    yy, xx = np.mgrid[0:41, 0:41]
    b = (yy - 20) ** 2 + (xx - 20) ** 2 <= 15 ** 2
    r, c, dist = thickest_point(b)
    assert (r, c) == (20, 20) and dist == pytest.approx(16.0, abs=1.0)

def test_thickest_no_foreground():
    with pytest.raises(ValueError): thickest_point(np.zeros((3, 3), bool))

def test_monotonic_from_edge():
    b = np.zeros((1, 12), bool); b[0, 2:10] = True
    d = chamfer_distance_transform(b)[0]
    assert list(d[2:6]) == [1.0, 2.0, 3.0, 4.0]
