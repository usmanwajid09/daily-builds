"""Tests for matrix_chain_order (optimal cost, parens, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from matrix_chain_order.matrix_chain_order import (
    matrix_chain_order,
    optimal_parenthesization,
)


def test_two_matrices():
    # A 10x20, B 20x30 -> 10*20*30 = 6000, only one order.
    assert matrix_chain_order([10, 20, 30]) == (6000, "(AB)")


def test_three_matrices_beats_naive():
    # ((AB)C) = 4500 vs (A(BC)) = 27000.
    assert matrix_chain_order([10, 30, 5, 60]) == (4500, "((AB)C)")


def test_clrs_six_matrix_example():
    cost, parens = matrix_chain_order([30, 35, 15, 5, 10, 20, 25])
    assert cost == 15125
    assert parens == "((A(BC))((DE)F))"


def test_single_matrix_costs_nothing():
    assert matrix_chain_order([10, 20]) == (0, "A")
    assert optimal_parenthesization([10, 20]) == "A"


def test_square_matrices_equal_either_way():
    cost, parens = matrix_chain_order([10, 10, 10, 10])
    assert cost == 2000  # two 10x10 multiplies either way
    assert parens in ("((AB)C)", "(A(BC))")


def test_parenthesization_names_all_matrices_once():
    _, parens = matrix_chain_order([5, 10, 3, 12, 5, 50, 6])
    letters = [c for c in parens if c.isalpha()]
    assert letters == list("ABCDEF")
    assert parens.count("(") == parens.count(")") == 5


def test_optimal_never_worse_than_left_to_right():
    dims = [40, 20, 30, 10, 30]
    cost, _ = matrix_chain_order(dims)
    # Left-to-right (((AB)C)D): 40*20*30 + 40*30*10 + 40*10*30 = 48000
    assert cost <= 48000


def test_tuple_input_accepted():
    assert matrix_chain_order((10, 30, 5, 60))[0] == 4500


def test_many_matrices_names_past_z():
    cost, parens = matrix_chain_order([2] * 30)  # 29 matrices
    assert cost == 28 * 8
    assert "A27" in parens or "A28" in parens or "A29" in parens


def test_too_few_dims_raises():
    with pytest.raises(ValueError, match="at least 2"):
        matrix_chain_order([10])
    with pytest.raises(ValueError):
        matrix_chain_order([])


def test_invalid_dims_raise():
    with pytest.raises(ValueError):
        matrix_chain_order([10, 0, 5])
    with pytest.raises(ValueError):
        matrix_chain_order([10, -3, 5])
    with pytest.raises(ValueError):
        matrix_chain_order([10, 2.5, 5])
    with pytest.raises(ValueError):
        matrix_chain_order([10, True, 5])
    with pytest.raises(ValueError):
        matrix_chain_order(None)
    with pytest.raises(ValueError):
        matrix_chain_order("10x20")
