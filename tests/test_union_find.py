"""Tests for union_find (merging, components, path compression, errors)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from union_find.union_find import UnionFind


def test_empty_structure():
    uf = UnionFind()
    assert len(uf) == 0
    assert uf.component_count() == 0
    assert uf.components() == []
    assert list(uf) == []


def test_initial_elements_deduplicated():
    uf = UnionFind([1, 2, 2, 3, 1])
    assert len(uf) == 3
    assert uf.component_count() == 3
    assert sorted(uf) == [1, 2, 3]
    assert all(uf.size(x) == 1 for x in uf)


def test_add_and_contains_and_order():
    uf = UnionFind()
    assert uf.add("a") is True
    assert uf.add("b") is True
    assert uf.add("a") is False
    assert "a" in uf and "zzz" not in uf
    assert list(uf) == ["a", "b"]  # insertion order
    assert len(uf) == 2 and uf.component_count() == 2


def test_union_merges_and_reports():
    uf = UnionFind([1, 2, 3])
    assert uf.connected(1, 2) is False
    assert uf.union(1, 2) is True
    assert uf.connected(1, 2) is True
    assert uf.connected(1, 3) is False
    assert uf.component_count() == 2
    assert uf.size(1) == 2 and uf.size(3) == 1
    assert uf.find(1) == uf.find(2)


def test_union_already_connected_returns_false():
    uf = UnionFind.from_pairs([(1, 2), (2, 3)])
    assert uf.union(1, 3) is False
    assert uf.union(1, 1) is False
    assert uf.component_count() == 1


def test_transitivity_and_components():
    uf = UnionFind(range(7))
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(3, 4)
    # 5 and 6 stay alone; groups ordered by first-seen element.
    assert uf.components() == [{0, 1, 2}, {3, 4}, {5}, {6}]
    assert uf.component(2) == {0, 1, 2}
    assert uf.connected(0, 2) and not uf.connected(2, 3)


def test_unknown_elements_raise_key_error():
    uf = UnionFind([1, 2])
    for call in (lambda: uf.find(99), lambda: uf.union(1, 99),
                 lambda: uf.union(99, 1), lambda: uf.connected(1, 99),
                 lambda: uf.component(99), lambda: uf.size(99)):
        with pytest.raises(KeyError):
            call()
    assert len(uf) == 2  # failed lookups create nothing


def test_unhashable_elements_rejected():
    uf = UnionFind([1])
    with pytest.raises(TypeError):
        uf.add([1, 2])
    with pytest.raises(TypeError):
        uf.find({"a": 1})
    assert [1, 2] not in uf  # containment stays a plain False


def test_generic_hashable_types():
    uf = UnionFind()
    elements = [1, "one", (1, 2), frozenset({3}), None, 2.5]
    uf.add_many(elements)
    uf.union(1, "one")
    uf.union((1, 2), None)
    assert uf.component_count() == 4
    assert uf.component(1) == {1, "one"}
    assert uf.connected((1, 2), None)
    assert not uf.connected(2.5, frozenset({3}))


def test_from_pairs_builds_groups():
    uf = UnionFind.from_pairs([("a", "b"), ("c", "d"), ("b", "c"),
                               ("e", "e")])
    assert uf.components() == [{"a", "b", "c", "d"}, {"e"}]
    assert UnionFind.from_pairs([]).component_count() == 0


def test_from_pairs_validation():
    for bad in ([(1, 2, 3)], [(1,)], [5], None, 42):
        with pytest.raises((ValueError, TypeError)):
            UnionFind.from_pairs(bad)
    with pytest.raises(TypeError):
        UnionFind.from_pairs([([1], 2)])  # unhashable element


def test_path_compression_flattens_chain():
    uf = UnionFind(range(10))
    # Hand-build a degenerate chain 9 -> 8 -> ... -> 0 (union by size
    # would never create one, so wire the parents directly).
    for i in range(1, 10):
        uf._parent[i] = i - 1
    assert uf.find(9) == 0
    assert all(uf._parent[i] == 0 for i in range(10))


def test_union_by_size_keeps_trees_shallow():
    uf = UnionFind(range(64))
    for step in (1, 2, 4, 8, 16, 32):
        for i in range(0, 64, step * 2):
            uf.union(i, i + step)
    assert uf.component_count() == 1
    assert uf.size(0) == 64
    depth = max(_depth(uf, i) for i in range(64))
    assert depth <= 7  # log2(64) + slack, not a 64-long chain


def _depth(uf, element):
    depth = 0
    while uf._parent[element] != element:
        element = uf._parent[element]
        depth += 1
    return depth


def test_large_structure():
    uf = UnionFind(range(1000))
    for i in range(0, 998, 2):
        uf.union(i, i + 2)       # all evens together
    for i in range(1, 999, 2):
        uf.union(i, i + 2)       # all odds together
    assert uf.component_count() == 2
    assert uf.size(0) == 500 and uf.size(999) == 500
    assert not uf.connected(0, 1)
    uf.union(0, 1)
    assert uf.component_count() == 1 and uf.size(500) == 1000


def test_component_returns_independent_copy():
    uf = UnionFind.from_pairs([(1, 2), (3, 4)])
    group = uf.component(1)
    group.add(999)
    group.discard(1)
    assert uf.component(1) == {1, 2}
    assert "2 elements" not in repr(uf)
    assert "4 elements" in repr(uf) and "2 components" in repr(uf)


def test_add_many_counts_new_only():
    uf = UnionFind(["a"])
    assert uf.add_many(["a", "b", "b", "c"]) == 2
    assert uf.add_many([]) == 0
    with pytest.raises(TypeError):
        uf.add_many(42)
    with pytest.raises(TypeError):
        UnionFind(42)
