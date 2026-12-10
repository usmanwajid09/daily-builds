import numpy as np
import pytest

from douglas_peucker_polygon.douglas_peucker import (
    perpendicular_distance,
    simplify_polygon,
    simplify_polyline,
)
from douglas_peucker_polygon.demo import noisy_circle


def test_perpendicular_distance_basic():
    assert perpendicular_distance((1, 1), (0, 0), (2, 0)) == pytest.approx(1.0)
    assert perpendicular_distance((1, 0), (0, 0), (2, 0)) == pytest.approx(0.0)


def test_perpendicular_distance_diagonal_line():
    # Distance from origin to line y = x - 2 is sqrt(2).
    assert perpendicular_distance((0, 0), (2, 0), (0, -2)) == pytest.approx(np.sqrt(2))


def test_perpendicular_distance_degenerate_segment():
    assert perpendicular_distance((3, 4), (0, 0), (0, 0)) == pytest.approx(5.0)


def test_collinear_points_reduce_to_endpoints():
    points = [(float(i), 2.0 * i) for i in range(10)]
    simplified = simplify_polyline(points, epsilon=0.01)
    assert simplified.tolist() == [[0.0, 0.0], [9.0, 18.0]]


def test_spike_kept_when_above_epsilon():
    points = [(0, 0), (1, 0), (2, 5), (3, 0), (4, 0)]
    simplified = simplify_polyline(points, epsilon=1.0)
    assert [2.0, 5.0] in simplified.tolist()


def test_spike_dropped_when_below_epsilon():
    points = [(0, 0), (1, 0), (2, 0.5), (3, 0), (4, 0)]
    simplified = simplify_polyline(points, epsilon=1.0)
    assert simplified.tolist() == [[0.0, 0.0], [4.0, 0.0]]


def test_endpoints_always_kept():
    rng = np.random.default_rng(0)
    points = np.column_stack([np.arange(50), rng.normal(0, 1, 50)])
    simplified = simplify_polyline(points, epsilon=10.0)
    assert np.array_equal(simplified[0], points[0])
    assert np.array_equal(simplified[-1], points[-1])


def test_zero_epsilon_keeps_noncollinear_points():
    x = np.linspace(0, 10, 21)
    points = np.column_stack([x, np.sin(x)])
    assert len(simplify_polyline(points, epsilon=0.0)) == len(points)


def test_larger_epsilon_never_keeps_more():
    circle = noisy_circle()
    counts = [len(simplify_polygon(circle, eps)) for eps in (0.1, 1.0, 5.0)]
    assert counts[0] >= counts[1] >= counts[2]


def test_closed_square_reduces_to_four_corners():
    # Square with extra collinear points along each side.
    points = [(0, 0), (5, 0), (10, 0), (10, 5), (10, 10),
              (5, 10), (0, 10), (0, 5)]
    simplified = simplify_polygon(points, epsilon=0.1)
    assert len(simplified) == 4
    assert {tuple(p) for p in simplified} == {
        (0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)}


def test_closed_tolerates_repeated_start():
    points = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
    simplified = simplify_polygon(points, epsilon=0.1)
    assert len(simplified) == 4


def test_simplified_points_are_subset_of_input():
    circle = noisy_circle()
    simplified = simplify_polygon(circle, epsilon=2.0)
    original = {tuple(p) for p in circle}
    assert all(tuple(p) in original for p in simplified)


def test_two_point_polyline_unchanged():
    points = [(1, 2), (3, 4)]
    assert simplify_polyline(points, epsilon=100).tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.parametrize("bad_epsilon", [-1.0, np.nan, np.inf, "x", True])
def test_invalid_epsilon_rejected(bad_epsilon):
    with pytest.raises(ValueError):
        simplify_polyline([(0, 0), (1, 1)], epsilon=bad_epsilon)


@pytest.mark.parametrize("bad_points", [[(0, 0)], [(0, 0, 0), (1, 1, 1)],
                                        [(0, np.nan), (1, 1)]])
def test_invalid_points_rejected(bad_points):
    with pytest.raises(ValueError):
        simplify_polyline(bad_points, epsilon=1.0)


def test_closed_identical_points_rejected():
    with pytest.raises(ValueError):
        simplify_polygon([(1, 1), (1, 1), (1, 1)], epsilon=0.1)
