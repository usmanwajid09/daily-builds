"""Tests for word_movers_distance.word_movers_distance."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from word_movers_distance.word_movers_distance import (
    nearest_document, wmd_matrix, word_movers_distance,
)

EMB = {
    "king": [2.0, 1.0], "queen": [2.0, -1.0],
    "man": [0.0, 1.0], "woman": [0.0, -1.0],
    "cat": [-3.0, 3.0], "dog": [-3.0, 2.0],
}


def test_identical_document_zero():
    assert word_movers_distance("king man", "king man", EMB) == pytest.approx(0.0)
    assert word_movers_distance("cat", "cat", EMB) == 0.0


def test_single_word_is_euclidean():
    # king (2,1) to man (0,1): distance 2
    assert word_movers_distance("king", "man", EMB) == pytest.approx(2.0)
    emb = {"a": [0.0, 0.0], "b": [3.0, 4.0]}
    assert word_movers_distance("a", "b", emb) == pytest.approx(5.0)


def test_known_value_split_mass():
    # "a" vs "a b": half the mass stays (0), half moves 2 -> 1.0
    emb = {"a": [0.0], "b": [2.0]}
    assert word_movers_distance("a", "a b", emb) == pytest.approx(1.0)


def test_word_frequencies_matter():
    emb = {"a": [0.0], "b": [2.0]}
    # 3/4 mass at a, 1/4 at b, target all at b: (3/4)*2 = 1.5
    assert word_movers_distance("a a a b", "b", emb) == pytest.approx(1.5)


def test_semantic_neighbours_close_without_overlap():
    close = word_movers_distance("king man", "queen woman", EMB)
    far = word_movers_distance("king man", "cat dog", EMB)
    assert close == pytest.approx(2.0)
    assert close < far


def test_symmetric():
    a = word_movers_distance("king cat", "queen dog man", EMB)
    b = word_movers_distance("queen dog man", "king cat", EMB)
    assert a == pytest.approx(b)


def test_exact_beats_greedy_when_greedy_is_suboptimal():
    # 1-D: p=0, x=1, q=3, y=-1.1. Greedy takes x->p (1) then
    # y->q (4.1): mean 2.55. Exact takes x->q (2), y->p (1.1): 1.55.
    emb = {"x": [1.0], "y": [-1.1], "p": [0.0], "q": [3.0]}
    exact = word_movers_distance("x y", "p q", emb, method="exact")
    greedy = word_movers_distance("x y", "p q", emb, method="greedy")
    assert exact == pytest.approx(1.55)
    assert greedy == pytest.approx(2.55)
    assert greedy >= exact


def test_greedy_agrees_on_simple_cases():
    assert word_movers_distance("king", "queen", EMB, method="greedy") == \
        pytest.approx(word_movers_distance("king", "queen", EMB))


def test_token_list_documents():
    assert word_movers_distance(["King", "man"], ["queen", "woman"],
                                 EMB) == pytest.approx(2.0)


def test_oov_raise_and_skip():
    with pytest.raises(ValueError, match="missing from embeddings"):
        word_movers_distance("king zebra", "queen", EMB)
    skipped = word_movers_distance("king zebra", "queen", EMB, oov="skip")
    assert skipped == pytest.approx(word_movers_distance("king", "queen", EMB))
    with pytest.raises(ValueError):
        word_movers_distance("zebra", "queen", EMB, oov="skip")


def test_wmd_matrix():
    docs = ["king man", "queen woman", "cat dog"]
    matrix = wmd_matrix(docs, EMB)
    assert len(matrix) == 3 and all(len(row) == 3 for row in matrix)
    assert all(matrix[i][i] == 0.0 for i in range(3))
    assert matrix[0][1] == matrix[1][0] == pytest.approx(2.0)
    assert matrix[0][2] > matrix[0][1]


def test_nearest_document():
    index, doc, distance = nearest_document(
        "king man", ["cat dog", "queen woman"], EMB)
    assert (index, doc) == (1, "queen woman")
    assert distance == pytest.approx(2.0)


def test_validation_errors():
    with pytest.raises(ValueError):
        word_movers_distance("", "king", EMB)
    with pytest.raises(ValueError):
        word_movers_distance("king", "queen", {})
    with pytest.raises(ValueError):
        word_movers_distance("king", "queen", EMB, method="fast")
    with pytest.raises(ValueError):
        word_movers_distance("king", "queen", EMB, oov="ignore")
    with pytest.raises(TypeError):
        word_movers_distance(42, "queen", EMB)


def test_embedding_validation():
    with pytest.raises(ValueError, match="dimension mismatch"):
        word_movers_distance("a", "b", {"a": [0.0], "b": [0.0, 1.0]})
    with pytest.raises(ValueError, match="finite"):
        word_movers_distance("a", "b", {"a": [float("inf")], "b": [0.0]})
    with pytest.raises(TypeError):
        word_movers_distance("a", "b", {"a": ["x"], "b": [0.0]})
    with pytest.raises(ValueError):
        wmd_matrix([], EMB)
    with pytest.raises(ValueError):
        nearest_document("king", [], EMB)
