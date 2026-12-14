"""Tests for zipf_law_analyzer.zipf_law_analyzer."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from zipf_law_analyzer.zipf_law_analyzer import (
    analyze_zipf,
    expected_frequency,
    fit_zipf,
    hapax_ratio,
    rank_frequency_table,
    tokenize,
    word_frequencies,
)


def test_tokenize_lowercases():
    assert tokenize("The Cat, the cat!") == ["the", "cat", "the", "cat"]


def test_word_frequencies():
    counts = word_frequencies("a b a c a b")
    assert counts == {"a": 3, "b": 2, "c": 1}


def test_rank_table_order_and_ranks():
    table = rank_frequency_table("b b a a a c")
    assert [(r["rank"], r["word"], r["frequency"]) for r in table] == [
        (1, "a", 3), (2, "b", 2), (3, "c", 1)]


def test_rank_table_ties_are_alphabetical():
    table = rank_frequency_table("zebra apple zebra apple mango")
    assert [r["word"] for r in table] == ["apple", "zebra", "mango"]


def test_rank_table_relative_frequency_and_top_n():
    table = rank_frequency_table("a a a b", top_n=1)
    assert len(table) == 1
    assert table[0]["relative_frequency"] == pytest.approx(0.75)


def test_perfect_zipf_fit():
    # Frequencies 60, 30, 20, 15, 12, 10 are exactly 60 / rank.
    tokens = []
    for word, freq in [("alpha", 60), ("beta", 30), ("gamma", 20),
                       ("delta", 15), ("epsilon", 12), ("zeta", 10)]:
        tokens += [word] * freq
    fit = fit_zipf(tokens)
    assert fit["exponent"] == pytest.approx(1.0, abs=1e-9)
    assert fit["slope"] == pytest.approx(-1.0, abs=1e-9)
    assert fit["constant"] == pytest.approx(60.0, abs=1e-6)
    assert fit["r_squared"] == pytest.approx(1.0, abs=1e-9)


def test_expected_frequency_formula():
    assert expected_frequency(1, 60.0, 1.0) == pytest.approx(60.0)
    assert expected_frequency(4, 60.0, 1.0) == pytest.approx(15.0)
    assert expected_frequency(2, 100.0, 2.0) == pytest.approx(25.0)


def test_hapax_ratio():
    assert hapax_ratio("a a b c") == pytest.approx(2 / 3)
    assert hapax_ratio("a a b b") == pytest.approx(0.0)
    assert hapax_ratio("a b c") == pytest.approx(1.0)


def test_analyze_zipf_structure_and_counts():
    result = analyze_zipf("the cat sat on the mat and the cat slept",
                          top_n=3)
    assert result["total_tokens"] == 10
    assert result["vocabulary_size"] == 7
    assert result["hapax_count"] == 5
    assert len(result["table"]) == 3
    assert result["table"][0]["word"] == "the"
    assert result["table"][0]["expected_frequency"] > 0
    assert 0.0 <= result["r_squared"] <= 1.0


def test_natural_text_exponent_positive():
    text = " ".join(["the"] * 20 + ["cat"] * 10 + ["sat"] * 5
                    + ["mat"] * 3 + ["dog", "ran", "fast"])
    assert fit_zipf(text)["exponent"] > 0


def test_empty_text_raises():
    with pytest.raises(ValueError):
        analyze_zipf("")
    with pytest.raises(ValueError):
        tokenize("123 !!!")


def test_single_distinct_word_cannot_fit():
    with pytest.raises(ValueError):
        fit_zipf("cat cat cat")


def test_invalid_top_n_raises():
    with pytest.raises(ValueError):
        rank_frequency_table("a b c", top_n=0)
    with pytest.raises(ValueError):
        analyze_zipf("a b c", top_n=-1)


def test_invalid_expected_frequency_args_raise():
    with pytest.raises(ValueError):
        expected_frequency(0, 60.0, 1.0)
    with pytest.raises(ValueError):
        expected_frequency(1, 0.0, 1.0)
