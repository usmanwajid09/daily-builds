"""Tests for prim_mst (MST correctness, forest, validation)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from prim_mst.prim_mst import minimum_spanning_forest, prim_mst

EDGES = [
    ("A", "B", 4), ("A", "C", 2), ("B", "C", 1), ("B", "D", 5),
    ("C", "D", 8), ("C", "E", 10), ("D", "E", 2), ("D", "F", 6),
    ("E", "F", 3),
]


def test_demo_graph_total_and_edge_count():
    total, chosen = prim_mst(EDGES, start="A")
    assert total == 13.0
    assert len(chosen) == 5  # n - 1 edges for 6 nodes
    assert sum(w for _, _, w in chosen) == total


def test_mst_edges_connect_all_nodes():
    _, chosen = prim_mst(EDGES)
    nodes = {n for u, v, _ in chosen for n in (u, v)}
    assert nodes == {"A", "B", "C", "D", "E", "F"}


def test_start_node_does_not_change_total():
    for start in "ABCDEF":
        assert prim_mst(EDGES, start=start)[0] == 13.0


def test_integer_nodes_with_num_nodes():
    edges = [(0, 1, 4), (0, 2, 2), (1, 2, 1), (1, 3, 5)]
    total, chosen = prim_mst(edges, num_nodes=4)
    assert total == 8.0 and len(chosen) == 3


def test_single_node_no_edges():
    assert prim_mst([], num_nodes=1) == (0.0, [])


def test_parallel_edges_picks_cheapest():
    total, chosen = prim_mst([(0, 1, 9), (0, 1, 3), (1, 2, 4)])
    assert total == 7.0
    assert (0, 1, 3.0) in chosen or (1, 0, 3.0) in chosen


def test_negative_weights_allowed():
    total, _ = prim_mst([(0, 1, -5), (1, 2, 2), (0, 2, 10)])
    assert total == -3.0


def test_disconnected_raises():
    with pytest.raises(ValueError, match="disconnected"):
        prim_mst([(0, 1, 1), (2, 3, 1)], num_nodes=4)


def test_forest_handles_disconnected():
    total, chosen, components = minimum_spanning_forest(
        [(0, 1, 1), (2, 3, 5)], num_nodes=5)  # node 4 isolated
    assert total == 6.0 and len(chosen) == 2 and components == 3


def test_forest_connected_graph_one_component():
    total, chosen, components = minimum_spanning_forest(EDGES)
    assert (total, len(chosen), components) == (13.0, 5, 1)


def test_empty_graph_raises():
    with pytest.raises(ValueError, match="no nodes"):
        prim_mst([])


def test_unknown_start_raises():
    with pytest.raises(ValueError, match="not in the graph"):
        prim_mst(EDGES, start="Z")


def test_self_loop_raises():
    with pytest.raises(ValueError, match="self-loop"):
        prim_mst([(0, 0, 1), (0, 1, 2)])


def test_bad_edges_raise():
    with pytest.raises(ValueError):
        prim_mst([(0, 1)])                    # not a triple
    with pytest.raises(ValueError):
        prim_mst([(0, 1, "cheap")])           # non-numeric weight
    with pytest.raises(ValueError):
        prim_mst([(0, 1, math.inf)])          # non-finite weight
    with pytest.raises(ValueError):
        prim_mst("not edges")
    with pytest.raises(ValueError):
        prim_mst(None)


def test_out_of_range_node_raises():
    with pytest.raises(ValueError, match="outside"):
        prim_mst([(0, 5, 1)], num_nodes=3)
    with pytest.raises(ValueError):
        prim_mst([(0, 1, 1)], num_nodes=-1)
