"""Tests for bellman_ford (negative weights, cycles, paths, validation)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from bellman_ford.bellman_ford import (
    NegativeCycleError,
    bellman_ford,
    reconstruct_path,
    shortest_path,
)

CLRS = [
    ("s", "t", 6), ("s", "y", 7),
    ("t", "x", 5), ("t", "y", 8), ("t", "z", -4),
    ("x", "t", -2),
    ("y", "x", -3), ("y", "z", 9),
    ("z", "x", 7), ("z", "s", 2),
]


def test_clrs_example_distances():
    distances, _ = bellman_ford(CLRS, "s")
    assert distances == {"s": 0.0, "t": 2.0, "x": 4.0, "y": 7.0, "z": -2.0}


def test_clrs_example_paths():
    _, predecessors = bellman_ford(CLRS, "s")
    assert reconstruct_path(predecessors, "s", "y") == ["s", "y"]
    assert reconstruct_path(predecessors, "s", "x") == ["s", "y", "x"]
    assert reconstruct_path(predecessors, "s", "t") == ["s", "y", "x", "t"]
    assert reconstruct_path(predecessors, "s", "z") == \
        ["s", "y", "x", "t", "z"]
    assert reconstruct_path(predecessors, "s", "s") == ["s"]


def test_negative_edge_beats_direct_edge():
    edges = [(0, 1, 10), (0, 2, 3), (2, 1, -5)]
    distances, predecessors = bellman_ford(edges, 0)
    assert distances[1] == -2.0
    assert reconstruct_path(predecessors, 0, 1) == [0, 2, 1]


def test_unreachable_is_inf_with_no_path():
    edges = [(0, 1, 1), (2, 3, 1)]
    distances, predecessors = bellman_ford(edges, 0, num_nodes=4)
    assert distances[1] == 1.0
    assert math.isinf(distances[2]) and math.isinf(distances[3])
    assert predecessors[3] is None
    assert reconstruct_path(predecessors, 0, 3) is None
    dist, path = shortest_path(edges, 0, 3, num_nodes=4)
    assert math.isinf(dist) and path is None


def test_num_nodes_keeps_isolated_nodes():
    distances, predecessors = bellman_ford([(0, 1, 2)], 0, num_nodes=5)
    assert set(distances) == set(range(5))
    assert all(math.isinf(distances[i]) for i in (2, 3, 4))
    assert predecessors[0] is None


def test_negative_cycle_raises_with_cycle():
    edges = [(0, 1, 1), (1, 2, -3), (2, 1, 1), (2, 3, 5)]
    with pytest.raises(NegativeCycleError) as excinfo:
        bellman_ford(edges, 0)
    assert isinstance(excinfo.value, ValueError)
    cycle = excinfo.value.cycle
    assert cycle[0] == cycle[-1]
    assert set(cycle) == {1, 2}


def test_unreachable_negative_cycle_is_ignored():
    edges = [(0, 1, 1), (5, 6, -2), (6, 5, 1)]  # cycle not reachable from 0
    distances, _ = bellman_ford(edges, 0)
    assert distances[1] == 1.0
    assert math.isinf(distances[5]) and math.isinf(distances[6])


def test_negative_self_loop_and_zero_cycle():
    with pytest.raises(NegativeCycleError):
        bellman_ford([(0, 0, -1)], 0)
    distances, _ = bellman_ford([(0, 1, 2), (1, 0, -2), (0, 0, 5)], 0)
    assert distances == {0: 0.0, 1: 2.0}  # zero cycle + positive self-loop


def test_parallel_edges_take_minimum():
    distances, _ = bellman_ford([(0, 1, 9), (0, 1, 3), (0, 1, 7)], 0)
    assert distances[1] == 3.0


def test_empty_edges_and_isolated_source():
    distances, predecessors = bellman_ford([], "only")
    assert distances == {"only": 0.0}
    assert reconstruct_path(predecessors, "only", "only") == ["only"]
    distances, _ = bellman_ford([], 2, num_nodes=4)
    assert distances[2] == 0.0 and math.isinf(distances[0])


def test_long_chain_reverse_edge_order():
    n = 60
    edges = [(i, i + 1, 1.5) for i in reversed(range(n - 1))]
    distances, predecessors = bellman_ford(edges, 0, num_nodes=n)
    assert distances[n - 1] == pytest.approx(1.5 * (n - 1))
    assert reconstruct_path(predecessors, 0, n - 1) == list(range(n))


def test_path_cost_matches_distance():
    weights = {(u, v): w for u, v, w in CLRS}
    distances, predecessors = bellman_ford(CLRS, "s")
    for target in distances:
        path = reconstruct_path(predecessors, "s", target)
        cost = sum(weights[(a, b)] for a, b in zip(path, path[1:]))
        assert cost == pytest.approx(distances[target])


def test_tuple_nodes_and_float_weights():
    edges = [((0, 0), (0, 1), 0.25), ((0, 1), (1, 1), -0.5)]
    dist, path = shortest_path(edges, (0, 0), (1, 1))
    assert dist == pytest.approx(-0.25)
    assert path == [(0, 0), (0, 1), (1, 1)]


def test_invalid_edges_rejected():
    for bad in (None, "edges", [(0, 1)], [(0, 1, 2, 3)], ["abc"],
                [(0, 1, "x")], [(0, 1, True)], [(0, 1, math.inf)],
                [(0, 1, math.nan)], [([0], 1, 2)], [42]):
        with pytest.raises(ValueError):
            bellman_ford(bad, 0)


def test_invalid_num_nodes_and_source_rejected():
    for bad_n in (0, -1, 2.5, "3", True):
        with pytest.raises(ValueError):
            bellman_ford([], 0, num_nodes=bad_n)
    with pytest.raises(ValueError):
        bellman_ford([(0, 5, 1)], 0, num_nodes=3)
    with pytest.raises(ValueError):
        bellman_ford([], 3, num_nodes=3)
    with pytest.raises(ValueError):
        bellman_ford([], ["unhashable"])


def test_reconstruct_and_shortest_path_validation():
    _, predecessors = bellman_ford(CLRS, "s")
    with pytest.raises(ValueError):
        reconstruct_path(predecessors, "s", "nope")
    with pytest.raises(ValueError):
        reconstruct_path(predecessors, "nope", "t")
    with pytest.raises(ValueError):
        reconstruct_path("not a dict", "s", "t")
    with pytest.raises(ValueError):
        reconstruct_path({"s": None, "a": "b", "b": "a"}, "s", "a")
    with pytest.raises(ValueError):
        shortest_path(CLRS, "s", "nope")
