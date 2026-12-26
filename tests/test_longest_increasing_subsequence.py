"""Tests for longest_increasing_subsequence (strict/non-decreasing)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from longest_increasing_subsequence.longest_increasing_subsequence import (
    lis_length,
    lis_sequence,
)


def _is_subsequence(sub, seq):
    it = iter(seq)
    return all(any(item == nxt for nxt in it) for item in sub)


def test_classic_example():
    seq = [10, 9, 2, 5, 3, 7, 101, 18]
    result = lis_sequence(seq)
    assert lis_length(seq) == 4 and len(result) == 4
    assert result == sorted(result) and len(set(result)) == 4
    assert _is_subsequence(result, seq)


def test_already_sorted():
    assert lis_sequence([1, 2, 3, 4, 5]) == [1, 2, 3, 4, 5]


def test_reverse_sorted():
    assert lis_length([5, 4, 3, 2, 1]) == 1
    assert len(lis_sequence([5, 4, 3, 2, 1])) == 1


def test_empty_and_single():
    assert lis_sequence([]) == [] and lis_length([]) == 0
    assert lis_sequence([42]) == [42]


def test_strict_excludes_duplicates():
    assert lis_sequence([1, 2, 2, 3, 3, 4]) == [1, 2, 3, 4]
    assert lis_length([7, 7, 7]) == 1


def test_non_decreasing_includes_duplicates():
    assert lis_sequence([1, 2, 2, 3, 3, 4], strict=False) == [1, 2, 2, 3, 3, 4]
    assert lis_length([7, 7, 7], strict=False) == 3


def test_negative_and_float_values():
    # [-3, -2, 0, 2.5] and [-3, -1.5, 0, 2.5] are both optimal (len 4).
    result = lis_sequence([-3, -1.5, -2, 0, 2.5])
    assert len(result) == 4
    assert result[0] == -3 and result[-1] == 2.5
    assert all(a < b for a, b in zip(result, result[1:]))


def test_tuple_input():
    assert lis_length((3, 1, 2)) == 2


def test_longer_sequence_validity():
    seq = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
    result = lis_sequence(seq)
    assert len(result) == 6  # e.g. 0, 2, 6, 9, 11, 15
    assert _is_subsequence(result, seq)
    assert all(a < b for a, b in zip(result, result[1:]))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        lis_sequence("123")
    with pytest.raises(ValueError):
        lis_sequence(None)
    with pytest.raises(ValueError):
        lis_sequence([1, "two", 3])
    with pytest.raises(ValueError):
        lis_sequence([1, True, 3])


def test_non_finite_raises():
    with pytest.raises(ValueError, match="finite"):
        lis_length([1, math.nan, 3])
    with pytest.raises(ValueError, match="finite"):
        lis_length([1, math.inf])


def test_bad_strict_flag_raises():
    with pytest.raises(ValueError, match="strict"):
        lis_sequence([1, 2], strict="yes")
