"""Tests for topological_sort (Kahn, DFS, cycles, levels, validation)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from topological_sort.topological_sort import (
    CycleError,
    build_graph,
    dependency_levels,
    is_valid_order,
    topological_sort_dfs,
    topological_sort_kahn,
)

PIPELINE = {
    "package": ["test", "docs"],
    "test": ["compile"],
    "compile": ["fetch", "codegen"],
    "docs": ["codegen"],
    "codegen": ["fetch"],
    "fetch": [],
    "lint": ["fetch"],
}


def test_kahn_and_dfs_produce_valid_orders():
    for sort in (topological_sort_kahn, topological_sort_dfs):
        order = sort(PIPELINE)
        assert sorted(order) == sorted(PIPELINE)
        assert is_valid_order(PIPELINE, order)
        assert order.index("fetch") < order.index("codegen") \
            < order.index("compile") < order.index("test") \
            < order.index("package")


def test_simple_chain_exact_order():
    graph = {"c": ["b"], "b": ["a"], "a": []}
    assert topological_sort_kahn(graph) == ["a", "b", "c"]
    assert topological_sort_dfs(graph) == ["a", "b", "c"]


def test_empty_and_single_node():
    assert topological_sort_kahn({}) == []
    assert topological_sort_dfs({}) == []
    assert dependency_levels({}) == []
    assert topological_sort_kahn({"only": []}) == ["only"]
    assert dependency_levels({"only": []}) == [["only"]]


def test_implicit_prerequisite_nodes_included():
    graph = {"compile": ["fetch"]}  # fetch never a key
    assert topological_sort_kahn(graph) == ["fetch", "compile"]
    assert topological_sort_dfs(graph) == ["fetch", "compile"]
    assert dependency_levels(graph) == [["fetch"], ["compile"]]


def test_deterministic_tie_breaking():
    graph = {"b": [], "a": [], "c": ["a", "b"]}
    assert topological_sort_kahn(graph) == ["b", "a", "c"]
    assert topological_sort_kahn(graph) == topological_sort_kahn(graph)


def test_dependency_levels():
    levels = dependency_levels(PIPELINE)
    assert levels[0] == ["fetch"]
    flat = [node for level in levels for node in level]
    assert sorted(flat) == sorted(PIPELINE)
    level_of = {n: i for i, lvl in enumerate(levels) for n in lvl}
    for node, prereqs in PIPELINE.items():
        for p in prereqs:
            assert level_of[p] < level_of[node]
    assert level_of["package"] == len(levels) - 1
    # Diamond: a -> {b, c} -> d gives three levels.
    diamond = {"d": ["b", "c"], "b": ["a"], "c": ["a"], "a": []}
    assert [sorted(l) for l in dependency_levels(diamond)] \
        == [["a"], ["b", "c"], ["d"]]


def test_cycle_detected_by_both():
    cyclic = {"a": ["c"], "b": ["a"], "c": ["b"], "free": []}
    for sort in (topological_sort_kahn, topological_sort_dfs):
        with pytest.raises(CycleError) as excinfo:
            sort(cyclic)
        assert set(excinfo.value.cycle) == {"a", "b", "c"}
        assert "cycle" in str(excinfo.value)
    with pytest.raises(CycleError):
        dependency_levels(cyclic)


def test_self_loop_is_a_cycle():
    for sort in (topological_sort_kahn, topological_sort_dfs):
        with pytest.raises(CycleError):
            sort({"a": ["a"]})


def test_cycle_error_is_value_error():
    assert issubclass(CycleError, ValueError)
    with pytest.raises(ValueError):
        topological_sort_kahn({"a": ["b"], "b": ["a"]})


def test_build_graph_from_edges():
    graph = build_graph([("a", "b"), ("b", "c"), ("a", "c"), ("a", "c")])
    assert graph == {"a": [], "b": ["a"], "c": ["b", "a"]}
    assert topological_sort_kahn(graph) == ["a", "b", "c"]
    assert build_graph([]) == {}


def test_is_valid_order():
    assert is_valid_order(PIPELINE, topological_sort_kahn(PIPELINE))
    assert not is_valid_order(PIPELINE, list(PIPELINE))       # wrong order
    assert not is_valid_order(PIPELINE, ["fetch"])            # missing nodes
    assert not is_valid_order(PIPELINE,
                              topological_sort_kahn(PIPELINE) + ["fetch"])
    assert not is_valid_order(PIPELINE, ["fetch"] * len(PIPELINE))


def test_random_dags():
    rng = random.Random(7)
    for _ in range(50):
        n = rng.randint(1, 25)
        # Edges only from lower to higher index -> guaranteed acyclic.
        graph = {i: [j for j in range(i) if rng.random() < 0.3]
                 for i in range(n)}
        for sort in (topological_sort_kahn, topological_sort_dfs):
            assert is_valid_order(graph, sort(graph))
        levels = dependency_levels(graph)
        assert sorted(n for lvl in levels for n in lvl) == list(range(n))


def test_duplicate_prerequisites_ignored():
    graph = {"b": ["a", "a", "a"], "a": []}
    assert topological_sort_kahn(graph) == ["a", "b"]
    assert dependency_levels(graph) == [["a"], ["b"]]


def test_invalid_graph_rejected():
    for bad in ([("a", "b")], "a->b", None, 42):
        with pytest.raises(ValueError):
            topological_sort_kahn(bad)
    for bad in ({"a": "b"}, {"a": None}, {"a": 3}, {"a": [["b"]]}):
        with pytest.raises(ValueError):
            topological_sort_dfs(bad)


def test_invalid_edges_rejected():
    for bad in ("ab", None, [("a",)], [("a", "b", "c")], ["ab"], [42],
                [("a", ["b"]) ]):
        with pytest.raises(ValueError):
            build_graph(bad)
    with pytest.raises(ValueError):
        is_valid_order(PIPELINE, "fetch codegen")
