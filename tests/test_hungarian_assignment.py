import itertools
import pytest
from hungarian_assignment.hungarian_assignment import (
    HungarianAssignment, assignment_cost, hungarian_assignment)


def brute(cost):
    n, m = len(cost), len(cost[0])
    if n <= m:
        return min(sum(cost[i][p[i]] for i in range(n))
                   for p in itertools.permutations(range(m), n))
    return min(sum(cost[p[j]][j] for j in range(m))
               for p in itertools.permutations(range(n), m))

def test_1x1():
    assert hungarian_assignment([[5]]) == ([(0, 0)], 5)

def test_identity_best():
    assignments, total = hungarian_assignment([[1, 9], [9, 1]])
    assert assignments == [(0, 0), (1, 1)] and total == 2

def test_known_4x4():
    cost = [[9,2,7,8],[6,4,3,7],[5,8,1,8],[7,6,9,4]]
    assignments, total = hungarian_assignment(cost)
    assert total == brute(cost) == 13
    assert sorted(c for _, c in assignments) == [0, 1, 2, 3]

def test_rectangular_more_cols():
    cost = [[4, 1, 3], [2, 0, 5]]
    assignments, total = hungarian_assignment(cost)
    assert len(assignments) == 2 and total == brute(cost)

def test_rectangular_more_rows():
    cost = [[4, 2], [1, 0], [3, 5]]
    assignments, total = hungarian_assignment(cost)
    assert len(assignments) == 2 and total == brute(cost)
    assert len({r for r, _ in assignments}) == 2

def test_negative_costs():
    cost = [[-5, 3], [2, -1]]
    assignments, total = hungarian_assignment(cost)
    assert total == brute(cost) == -6

def test_float_costs():
    assignments, total = hungarian_assignment([[0.5, 2.0], [2.0, 0.25]])
    assert total == pytest.approx(0.75)

def test_matches_brute_randomish():
    cost = [[(i * 3 + j * 7) % 11 for j in range(5)] for i in range(5)]
    _, total = hungarian_assignment(cost)
    assert total == brute(cost)

def test_assignment_cost():
    cost = [[1, 9], [9, 1]]
    assert assignment_cost(cost, [(0, 0), (1, 1)]) == 2
    with pytest.raises(ValueError):
        assignment_cost(cost, [(0, 0), (1, 0)])
    with pytest.raises(ValueError):
        assignment_cost(cost, [(0, 5)])

def test_class_wrapper():
    solver = HungarianAssignment([[2, 1], [1, 2]])
    assert solver.total_cost == 2 and len(solver.assignments) == 2

def test_invalid_matrices():
    for bad in [[], [[]], [[1, 2], [3]], [[1, "x"]], [[float("nan")]], "nope"]:
        with pytest.raises(ValueError):
            hungarian_assignment(bad)
