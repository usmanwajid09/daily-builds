"""Tests for cider_score.cider."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cider_score.cider import cider, corpus_cider, document_frequencies


def test_identical_to_sole_reference_is_one():
    assert cider("a cat sits on a mat",
                 ["a cat sits on a mat"]) == pytest.approx(1.0)


def test_identical_short_caption_is_one():
    assert cider("a cat", ["a cat"]) == pytest.approx(1.0)
    assert cider("cat cat cat", ["cat cat cat"]) == pytest.approx(1.0)


def test_no_overlap_is_zero():
    assert cider("dog", ["cat bird"]) == pytest.approx(0.0)


def test_single_token_averaged_over_references():
    # Cosine 1 vs "cat", 0 vs "dog".
    assert cider("cat", ["cat", "dog"]) == pytest.approx(0.5)


def test_case_and_punctuation_ignored():
    assert cider("A Cat!", ["a cat"]) == pytest.approx(1.0)


def test_partial_match_hand_computed_unigrams():
    # df from the sole reference: idf(cat)=1, idf(dog)=1+ln2.
    expected = 1 / math.sqrt(1 + (1 + math.log(2)) ** 2)
    assert cider("cat dog", ["cat"], n_max=1) == pytest.approx(expected)
    # Default orders 1..2 for a 2-token candidate; bigram cosine is 0.
    assert cider("cat dog", ["cat"]) == pytest.approx(expected / 2)


def test_better_caption_scores_higher():
    refs = ["a cat sits on a mat", "a cat is sitting on the mat"]
    good = cider("a cat sits on a mat", refs)
    bad = cider("a dog runs in the park", refs)
    assert good > bad
    assert 0.0 <= bad < good <= 1.0


def test_document_frequencies():
    df, num_docs = document_frequencies([["a cat", "a dog"], ["a bird"]])
    assert num_docs == 3
    assert df[(1, ("a",))] == 3
    assert df[(1, ("cat",))] == 1
    assert df[(2, ("a", "cat"))] == 1


def test_corpus_cider_identical_is_one():
    assert corpus_cider(["a cat", "a dog"],
                        [["a cat"], ["a dog"]]) == pytest.approx(1.0)


def test_corpus_cider_mean():
    # First candidate matches its reference, second shares nothing.
    assert corpus_cider(["cat", "dog"],
                        [["cat"], ["cat"]]) == pytest.approx(0.5)


def test_token_list_input():
    assert cider(["a", "cat"], [["a", "cat"]]) == pytest.approx(1.0)


def test_empty_candidate_or_references_raise():
    with pytest.raises(ValueError):
        cider("", ["a cat"])
    with pytest.raises(ValueError):
        cider("a cat", [])
    with pytest.raises(ValueError):
        cider("a cat", ["a cat", ""])


def test_references_as_single_string_raises():
    with pytest.raises(TypeError):
        cider("a cat", "a cat")


def test_n_max_validation():
    with pytest.raises(ValueError):
        cider("a cat", ["a cat"], n_max=0)
    with pytest.raises(TypeError):
        cider("a cat", ["a cat"], n_max=2.5)


def test_corpus_validation():
    with pytest.raises(ValueError):
        corpus_cider([], [])
    with pytest.raises(ValueError):
        corpus_cider(["a cat"], [["a cat"], ["a dog"]])


def test_df_without_num_documents_raises():
    with pytest.raises(ValueError):
        cider("a cat", ["a cat"], df={})
