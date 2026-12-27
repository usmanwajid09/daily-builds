import pytest
from edit_distance_dp.edit_distance_dp import (
    EditDistance, edit_distance, edit_operations, similarity_ratio)


def apply_ops(a, ops):
    out, i = [], 0
    for op, ca, cb in ops:
        if op == "keep":
            assert a[i] == ca == cb; out.append(cb); i += 1
        elif op == "substitute":
            assert a[i] == ca; out.append(cb); i += 1
        elif op == "delete":
            assert a[i] == ca and cb is None; i += 1
        elif op == "insert":
            assert ca is None; out.append(cb)
        else:
            raise AssertionError(op)
    assert i == len(a)
    return "".join(out)


def test_identical():
    assert edit_distance("abc", "abc") == 0

def test_empty():
    assert edit_distance("", "") == 0
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3

def test_classic_kitten():
    assert edit_distance("kitten", "sitting") == 3

def test_single_substitute():
    assert edit_distance("cat", "cut") == 1

def test_symmetry_unit_costs():
    assert edit_distance("flaw", "lawn") == edit_distance("lawn", "flaw") == 2

def test_weighted_substitute_expensive():
    # delete+insert (2) beats substitute (5)
    assert edit_distance("a", "b", substitute_cost=5) == 2

def test_weighted_insert():
    assert edit_distance("", "ab", insert_cost=3) == 6

def test_operations_reconstruct():
    for a, b in [("kitten", "sitting"), ("", "xy"), ("abc", ""), ("same", "same"), ("flaw", "lawn")]:
        assert apply_ops(a, edit_operations(a, b)) == b

def test_operations_cost_matches_distance():
    ops = edit_operations("kitten", "sitting")
    assert sum(1 for op, _, _ in ops if op != "keep") == edit_distance("kitten", "sitting")

def test_similarity_ratio():
    assert similarity_ratio("", "") == 1.0
    assert similarity_ratio("abc", "abc") == 1.0
    assert similarity_ratio("abc", "xyz") == 0.0
    assert 0 < similarity_ratio("kitten", "sitting") < 1

def test_class_wrapper():
    calc = EditDistance(substitute_cost=2)
    assert calc.distance("a", "b") == 2
    assert apply_ops("cat", calc.operations("cat", "cut")) == "cut"

def test_invalid_inputs():
    with pytest.raises(ValueError):
        edit_distance(123, "a")
    with pytest.raises(ValueError):
        edit_distance("a", "b", insert_cost=0)
    with pytest.raises(ValueError):
        edit_distance("a", "b", delete_cost=-1)
    with pytest.raises(ValueError):
        similarity_ratio(None, "a")
