"""Tests for kruskal_mst."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from kruskal_mst.kruskal_mst import kruskal_mst, mst_weight


def test_simple_path():
    mst, total, comp = kruskal_mst(4, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 10)])
    assert total == 6 and comp == 1 and len(mst) == 3


def test_skips_cycle_edge():
    mst, total, _ = kruskal_mst(3, [(0, 1, 1), (1, 2, 1), (0, 2, 5)])
    assert total == 2 and (0, 2, 5) not in mst


def test_disconnected_forest():
    mst, total, comp = kruskal_mst(5, [(0, 1, 1), (2, 3, 2)])
    assert comp == 3 and len(mst) == 2 and total == 3


def test_single_node():
    assert kruskal_mst(1, []) == ([], 0, 1)


def test_negative_weights():
    _, total, _ = kruskal_mst(3, [(0, 1, -5), (1, 2, 1), (0, 2, 1)])
    assert total == -4


def test_edges_sorted_by_weight():
    mst, _, _ = kruskal_mst(4, [(0, 3, 9), (0, 1, 1), (1, 2, 2), (2, 3, 3)])
    assert [w for _, _, w in mst] == sorted(w for _, _, w in mst)


def test_parallel_edges_picks_cheaper():
    _, total, _ = kruskal_mst(2, [(0, 1, 7), (0, 1, 3)])
    assert total == 3


def test_mst_weight_helper():
    assert mst_weight(3, [(0, 1, 4), (1, 2, 6), (0, 2, 20)]) == 10


def test_validation():
    with pytest.raises(ValueError):
        kruskal_mst(0, [])
    with pytest.raises(ValueError):
        kruskal_mst(3, [(0, 3, 1)])
    with pytest.raises(ValueError):
        kruskal_mst(3, [(1, 1, 1)])
    with pytest.raises(ValueError):
        kruskal_mst(3, [(0, 1)])
    with pytest.raises(ValueError):
        kruskal_mst(3, [(0, 1, "heavy")])


def test_complete_graph_known_answer():
    # complete graph, weight = |i-j| -> MST is the path, total n-1
    n = 8
    edges = [(i, j, abs(i - j)) for i in range(n) for j in range(i + 1, n)]
    mst, total, comp = kruskal_mst(n, edges)
    assert total == n - 1 and comp == 1
