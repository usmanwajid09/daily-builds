"""Tests for floyd_warshall (all pairs, paths, cycles, validation)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from floyd_warshall.floyd_warshall import (
    NegativeCycleError,
    floyd_warshall,
    from_edges,
    reconstruct_path,
    shortest_path,
)

INF = math.inf
GRAPH = [
    [0, 3, INF, 7],
    [8, 0, 2, INF],
    [5, INF, 0, 1],
    [2, INF, INF, 0],
]
EXPECTED = np.array([
    [0, 3, 5, 6],
    [5, 0, 2, 3],
    [3, 6, 0, 1],
    [2, 5, 7, 0],
], dtype=float)


def test_known_all_pairs_distances():
    dist, _ = floyd_warshall(GRAPH)
    np.testing.assert_array_equal(dist, EXPECTED)


def test_path_reconstruction():
    _, next_hop = floyd_warshall(GRAPH)
    assert reconstruct_path(next_hop, 0, 3) == [0, 1, 2, 3]
    assert reconstruct_path(next_hop, 2, 1) == [2, 3, 0, 1]
    assert reconstruct_path(next_hop, 1, 1) == [1]
    assert reconstruct_path(next_hop, 3, 0) == [3, 0]


def test_negative_weights_without_cycle():
    dist, next_hop = floyd_warshall(
        [[0, -2, INF], [INF, 0, -1], [4, INF, 0]])
    np.testing.assert_array_equal(
        dist, [[0, -2, -3], [3, 0, -1], [4, 2, 0]])
    assert reconstruct_path(next_hop, 0, 2) == [0, 1, 2]
    assert reconstruct_path(next_hop, 2, 1) == [2, 0, 1]


def test_unreachable_pairs_are_inf():
    dist, next_hop = floyd_warshall(
        [[0, 1, INF, INF], [INF, 0, INF, INF],
         [INF, INF, 0, 2], [INF, INF, INF, 0]])
    assert math.isinf(dist[0, 3]) and math.isinf(dist[3, 0])
    assert next_hop[0, 3] == -1
    assert reconstruct_path(next_hop, 0, 3) is None
    distance, path = shortest_path(dist, next_hop, 0, 3)
    assert math.isinf(distance) and path is None
    assert shortest_path(dist, next_hop, 2, 3) == (2.0, [2, 3])


def test_single_node_and_no_edges():
    dist, next_hop = floyd_warshall([[0]])
    np.testing.assert_array_equal(dist, [[0.0]])
    assert reconstruct_path(next_hop, 0, 0) == [0]
    dist, next_hop = floyd_warshall([[0, INF], [INF, 0]])
    assert math.isinf(dist[0, 1]) and math.isinf(dist[1, 0])
    np.testing.assert_array_equal(np.diag(dist), [0.0, 0.0])


def test_negative_cycle_raises():
    with pytest.raises(NegativeCycleError) as excinfo:
        floyd_warshall([[0, 1, INF], [INF, 0, -3], [-1, INF, 0]])
    assert isinstance(excinfo.value, ValueError)
    assert excinfo.value.node in (0, 1, 2)


def test_negative_self_loop_is_cycle_positive_ignored():
    with pytest.raises(NegativeCycleError):
        floyd_warshall([[0, 1], [1, -0.5]])
    dist, _ = floyd_warshall([[5, 1], [1, 9]])  # costly self-loops ignored
    np.testing.assert_array_equal(dist, [[0, 1], [1, 0]])


def test_zero_weight_cycle_allowed():
    dist, next_hop = floyd_warshall([[0, 2, INF], [-2, 0, 3], [INF, INF, 0]])
    np.testing.assert_array_equal(dist, [[0, 2, 5], [-2, 0, 3],
                                         [INF, INF, 0]])
    assert reconstruct_path(next_hop, 0, 2) == [0, 1, 2]


def test_input_not_modified():
    graph = np.array(GRAPH, dtype=float)
    snapshot = graph.copy()
    floyd_warshall(graph)
    np.testing.assert_array_equal(graph, snapshot)


def test_from_edges_builds_matrix_with_parallel_min():
    graph = from_edges(3, [(0, 1, 9), (0, 1, 3), (1, 2, -2), (2, 0, 5)])
    assert graph[0, 1] == 3 and graph[1, 2] == -2
    assert math.isinf(graph[0, 2]) and graph[1, 1] == 0
    dist, next_hop = floyd_warshall(graph)
    assert dist[0, 2] == 1.0
    assert reconstruct_path(next_hop, 0, 2) == [0, 1, 2]


def test_path_costs_match_distances_random_graph():
    rng = np.random.default_rng(3)
    n = 9
    graph = np.where(rng.random((n, n)) < 0.45,
                     rng.integers(1, 20, size=(n, n)).astype(float), INF)
    np.fill_diagonal(graph, 0.0)
    dist, next_hop = floyd_warshall(graph)
    for i in range(n):
        for j in range(n):
            path = reconstruct_path(next_hop, i, j)
            if math.isinf(dist[i, j]):
                assert path is None
            else:
                cost = sum(graph[a, b] for a, b in zip(path, path[1:]))
                assert cost == pytest.approx(dist[i, j])
                assert path[0] == i and path[-1] == j


def test_triangle_inequality_holds():
    dist, _ = floyd_warshall(GRAPH)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                assert dist[i, j] <= dist[i, k] + dist[k, j] + 1e-9


def test_invalid_matrices_rejected():
    for bad in (None, "graph", [], [[0, 1]], [[0, 1], [2]],
                [[0, "x"], [1, 0]], [[0, True], [1, 0]],
                [[0, math.nan], [1, 0]], [[0, -INF], [1, 0]],
                [0, 1], np.zeros((2, 3)), np.zeros((0, 0))):
        with pytest.raises(ValueError):
            floyd_warshall(bad)


def test_from_edges_validation():
    for bad_n in (0, -2, 1.5, "3", True):
        with pytest.raises(ValueError):
            from_edges(bad_n, [])
    for bad in (None, "edges", [(0, 3, 1)], [(-1, 0, 1)], [(0, 1)],
                [(0, 1, INF)], [(0, 1, "x")], [(0.5, 1, 2)]):
        with pytest.raises(ValueError):
            from_edges(3, bad)


def test_reconstruct_validation():
    dist, next_hop = floyd_warshall(GRAPH)
    for i, j in ((-1, 0), (0, 4), (0, "1"), (True, 1)):
        with pytest.raises(ValueError):
            reconstruct_path(next_hop, i, j)
    with pytest.raises(ValueError):
        reconstruct_path([[0, 1]], 0, 1)
    with pytest.raises(ValueError):
        shortest_path(np.zeros((2, 2)), next_hop, 0, 1)
