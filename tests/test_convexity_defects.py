"""Tests for convexity_defects."""

import numpy as np
import pytest

from convexity_defects.model import (
    convex_hull,
    convexity_defects,
    point_line_distance,
    polygon_area,
)
from convexity_defects.demo import make_star_contour


def _square_contour():
    # Square with a notch cut into the top edge: concave vertex (5, 6).
    raw = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (6.0, 10.0),
           (5.0, 6.0), (4.0, 10.0), (0.0, 10.0)]
    contour = []
    for i in range(len(raw)):
        a = np.array(raw[i])
        b = np.array(raw[(i + 1) % len(raw)])
        for t in np.linspace(0.0, 1.0, 8, endpoint=False):
            contour.append(a + t * (b - a))
    return np.array(contour)


def test_star_has_five_defects():
    contour = make_star_contour()
    hull = convex_hull(contour)
    assert hull.shape[0] == 5
    defects = convexity_defects(contour, hull=hull)
    assert len(defects) == 5
    depths = sorted(d["depth"] for d in defects)
    assert all(d > 10.0 for d in depths)
    # All five inner vertices sit at the same depth by symmetry.
    assert max(depths) - min(depths) < 0.01


def test_notched_square_has_one_defect_of_depth_four():
    contour = _square_contour()
    defects = convexity_defects(contour, min_depth=1.0)
    assert len(defects) == 1
    defect = defects[0]
    assert defect["depth"] == pytest.approx(4.0, abs=1e-9)
    assert defect["farthest"] == pytest.approx((5.0, 6.0))


def test_convex_shape_has_no_defects():
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.column_stack([40 + 20 * np.cos(angles),
                              40 + 20 * np.sin(angles)])
    assert convexity_defects(circle) == []


def test_hull_of_square_is_four_corners():
    points = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0],
                       [0.0, 10.0], [5.0, 5.0], [2.0, 8.0]])
    hull = convex_hull(points)
    assert hull.shape == (4, 2)
    expected = {(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}
    assert {(round(v[0], 6), round(v[1], 6)) for v in hull} == expected


def test_hull_drops_collinear_edge_points():
    points = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0],
                       [10.0, 10.0], [0.0, 10.0]])
    hull = convex_hull(points)
    assert hull.shape[0] == 4


def test_hull_is_counterclockwise():
    contour = make_star_contour()
    hull = convex_hull(contour)
    assert polygon_area(hull) > 0


def test_point_line_distance_known_value():
    assert point_line_distance((5.0, 6.0), (0.0, 10.0), (10.0, 10.0)) \
        == pytest.approx(4.0)
    assert point_line_distance((3.0, 4.0), (0.0, 0.0), (10.0, 0.0)) \
        == pytest.approx(4.0)


def test_point_line_distance_degenerate_line_raises():
    with pytest.raises(ValueError, match="must differ"):
        point_line_distance((1.0, 1.0), (2.0, 2.0), (2.0, 2.0))


def test_min_depth_filters_shallow_defects():
    contour = _square_contour()
    assert len(convexity_defects(contour, min_depth=5.0)) == 0
    assert len(convexity_defects(contour, min_depth=3.0)) == 1


def test_too_few_points_raises():
    with pytest.raises(ValueError, match="at least 3 points"):
        convex_hull(np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="at least 3 points"):
        convexity_defects(np.array([[0.0, 0.0]]))


def test_duplicate_points_do_not_break_hull():
    points = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0],
                       [10.0, 10.0], [0.0, 10.0], [0.0, 10.0]])
    hull = convex_hull(points)
    assert hull.shape[0] == 4


def test_negative_min_depth_raises():
    contour = _square_contour()
    with pytest.raises(ValueError, match="min_depth"):
        convexity_defects(contour, min_depth=-1.0)
