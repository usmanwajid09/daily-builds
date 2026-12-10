import numpy as np
import pytest

from chain_code_features.chain_code import (
    chain_code,
    direction_histogram,
    first_difference,
    min_cyclic_rotation,
    perimeter,
    shape_number,
)
from chain_code_features.demo import square_boundary


def test_straight_line_east():
    points = [(5, c) for c in range(6)]
    assert chain_code(points).tolist() == [0] * 5


def test_all_eight_directions():
    points = [(5, 5), (5, 6), (6, 7), (7, 7), (8, 6),
              (8, 5), (7, 4), (6, 4), (5, 5)]
    assert chain_code(points).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_square_closed_code():
    codes = chain_code(square_boundary(side=4), closed=True)
    assert codes.tolist() == [0] * 4 + [2] * 4 + [4] * 4 + [6] * 4


def test_closed_tolerates_repeated_start():
    points = square_boundary(side=2)
    codes_a = chain_code(points, closed=True)
    codes_b = chain_code(points + [points[0]], closed=True)
    assert np.array_equal(codes_a, codes_b)


def test_first_difference_open():
    assert first_difference([0, 0, 2, 2, 4]).tolist() == [0, 2, 0, 2]


def test_first_difference_closed_wraps():
    diff = first_difference([0, 2, 4, 6], closed=True)
    assert diff.tolist() == [2, 2, 2, 2]


def test_shape_number_square():
    codes = chain_code(square_boundary(side=4), closed=True)
    assert shape_number(codes) == (0, 0, 0, 2) * 4


def test_shape_number_start_point_invariant():
    codes = chain_code(square_boundary(side=3), closed=True)
    rotated = np.roll(codes, 5)
    assert shape_number(codes) == shape_number(rotated)


def test_shape_number_rotation_invariant():
    codes = chain_code(square_boundary(side=3), closed=True)
    rotated_shape = (codes + 2) % 8  # same square turned 90 degrees
    assert shape_number(codes) == shape_number(rotated_shape)


def test_min_cyclic_rotation():
    assert min_cyclic_rotation([2, 0, 1]) == (0, 1, 2)
    assert min_cyclic_rotation([1, 1, 0, 1]) == (0, 1, 1, 1)


def test_perimeter_square_and_diagonal():
    codes = chain_code(square_boundary(side=4), closed=True)
    assert perimeter(codes) == pytest.approx(16.0)
    assert perimeter([1, 1, 1]) == pytest.approx(3 * np.sqrt(2))


def test_direction_histogram():
    codes = chain_code(square_boundary(side=4), closed=True)
    hist = direction_histogram(codes)
    assert hist.tolist() == [4, 0, 4, 0, 4, 0, 4, 0]
    assert direction_histogram(codes, normalized=True).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("bad_points", [
    [(0, 0)],                       # too few
    [(0, 0), (0, 2)],               # step too large
    [(0, 0), (0, 0)],               # zero step
    [(0.5, 0), (0.5, 1)],           # non-integer
    [(0, 0, 0), (0, 1, 0)],         # wrong shape
])
def test_invalid_points_rejected(bad_points):
    with pytest.raises(ValueError):
        chain_code(bad_points)


def test_invalid_codes_rejected():
    with pytest.raises(ValueError):
        perimeter([0, 8])
    with pytest.raises(ValueError):
        direction_histogram([])
    with pytest.raises(ValueError):
        first_difference([3])
