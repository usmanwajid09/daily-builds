"""Tests for dijkstra_pathfinder."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from dijkstra_pathfinder.dijkstra_pathfinder import (build_graph, dijkstra,
                                                     reachable,
                                                     shortest_path,
                                                     validate_graph)

GRAPH = {"A": {"B": 4, "C": 1}, "B": {"D": 1},
         "C": {"B": 2, "D": 5}, "D": {}, "E": {}}


def test_distances_from_source():
    dist = dijkstra(GRAPH, "A")
    assert dist == {"A": 0.0, "B": 3.0, "C": 1.0, "D": 4.0, "E": math.inf}


def test_shortest_path_reconstruction():
    assert shortest_path(GRAPH, "A", "D") == (4.0, ["A", "C", "B", "D"])
    assert shortest_path(GRAPH, "A", "B") == (3.0, ["A", "C", "B"])


def test_unreachable_target():
    dist, path = shortest_path(GRAPH, "A", "E")
    assert dist == math.inf and path == []


def test_source_equals_target():
    assert shortest_path(GRAPH, "A", "A") == (0.0, ["A"])


def test_directed_edges_not_traversed_backwards():
    assert dijkstra(GRAPH, "D")["A"] == math.inf
    assert reachable(GRAPH, "C") == {"C", "B", "D"}


def test_edge_list_form_accepted():
    graph = {"A": [("B", 2)], "B": []}
    assert dijkstra(graph, "A") == {"A": 0.0, "B": 2.0}


def test_zero_weight_edges():
    graph = {"A": {"B": 0}, "B": {"C": 0}, "C": {}}
    assert shortest_path(graph, "A", "C") == (0.0, ["A", "B", "C"])


def test_build_graph_undirected():
    graph = build_graph([("A", "B", 3), ("B", "C", 4)], undirected=True)
    assert shortest_path(graph, "C", "A") == (7.0, ["C", "B", "A"])


def test_build_graph_directed_and_validation():
    graph = build_graph([("A", "B", 3)])
    assert dijkstra(graph, "B")["A"] == math.inf
    with pytest.raises(ValueError):
        build_graph([])
    with pytest.raises(ValueError):
        build_graph([("A", "B")])
    with pytest.raises(ValueError):
        build_graph([("A", "B", 1), ("A", "B", 2)])


def test_negative_weight_rejected():
    with pytest.raises(ValueError, match="negative"):
        dijkstra({"A": {"B": -1}, "B": {}}, "A")
    with pytest.raises(ValueError, match="negative"):
        build_graph([("A", "B", -5)])


def test_unknown_neighbour_rejected():
    with pytest.raises(ValueError, match="unknown node"):
        validate_graph({"A": {"Z": 1}})


def test_unknown_source_and_target_rejected():
    with pytest.raises(ValueError, match="unknown source"):
        dijkstra(GRAPH, "Z")
    with pytest.raises(ValueError, match="unknown target"):
        shortest_path(GRAPH, "A", "Z")


def test_bad_weights_rejected():
    for bad in ("fast", True, None, math.inf, math.nan):
        with pytest.raises(ValueError):
            validate_graph({"A": {"B": bad}, "B": {}})


def test_malformed_graph_rejected():
    for bad in ([], {}, {"A": 5}, {"A": [("B",)]}, {"A": [("B", 1, 2)]}):
        with pytest.raises(ValueError):
            validate_graph(bad)


def test_duplicate_edge_in_list_form_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate_graph({"A": [("B", 1), ("B", 2)], "B": {}})


def test_integer_nodes_and_float_weights():
    graph = {1: {2: 1.5, 3: 4}, 2: {3: 1.5}, 3: {}}
    assert shortest_path(graph, 1, 3) == (3.0, [1, 2, 3])
