"""Tests for lcs_dp (length, reconstruction, table, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lcs_dp.lcs_dp import lcs_length, lcs_sequence, lcs_table


def _is_subsequence(sub, seq):
    it = iter(seq)
    return all(any(item == nxt for nxt in it) for item in sub)


def test_classic_textbook_example():
    assert lcs_length("ABCBDAB", "BDCABA") == 4
    result = lcs_sequence("ABCBDAB", "BDCABA")
    assert len(result) == 4
    assert _is_subsequence(result, "ABCBDAB")
    assert _is_subsequence(result, "BDCABA")


def test_identical_strings():
    assert lcs_sequence("hello", "hello") == "hello"
    assert lcs_length("hello", "hello") == 5


def test_no_common_characters():
    assert lcs_length("abc", "xyz") == 0
    assert lcs_sequence("abc", "xyz") == ""


def test_empty_inputs():
    assert lcs_length("", "abc") == 0
    assert lcs_sequence("", "") == ""
    assert lcs_sequence([], [1, 2]) == []


def test_one_is_subsequence_of_other():
    assert lcs_sequence("ace", "abcde") == "ace"
    assert lcs_length("abcde", "ace") == 3


def test_list_inputs_return_list():
    assert lcs_sequence([1, 2, 3, 4], [2, 4, 1]) == [2, 4]
    assert lcs_length((1, 2, 3), (3, 2, 1)) == 1


def test_mixed_string_and_list():
    assert lcs_sequence("abc", ["a", "x", "c"]) == ["a", "c"]


def test_repeated_characters():
    assert lcs_length("aaaa", "aa") == 2
    assert lcs_sequence("aaaa", "aa") == "aa"


def test_dna_example():
    a = "ACCGGTCGAGTGCGCGGAAGCCGGCCGAA"
    b = "GTCGTTCGGAATGCCGTTGCTCTGTAAA"
    result = lcs_sequence(a, b)
    assert len(result) == lcs_length(a, b) == 20
    assert _is_subsequence(result, a) and _is_subsequence(result, b)


def test_table_shape_and_corners():
    table = lcs_table("AB", "BA")
    assert len(table) == 3 and all(len(row) == 3 for row in table)
    assert table[0] == [0, 0, 0]
    assert table[-1][-1] == 1


def test_symmetry():
    assert lcs_length("kitten", "sitting") == lcs_length("sitting", "kitten")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        lcs_length(None, "abc")
    with pytest.raises(ValueError):
        lcs_length("abc", 42)
    with pytest.raises(ValueError):
        lcs_sequence(b"abc", b"abc")
    with pytest.raises(ValueError):
        lcs_table({"a": 1}, "abc")
