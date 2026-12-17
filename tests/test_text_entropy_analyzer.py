"""Tests for text_entropy_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from text_entropy_analyzer.text_entropy_analyzer import (
    analyze_text,
    char_entropy,
    char_perplexity,
    compare_texts,
    entropy_from_counts,
    max_entropy,
    perplexity_from_entropy,
    redundancy,
    tokenize_words,
    word_entropy,
    word_perplexity,
)


def test_single_symbol_zero_entropy():
    assert char_entropy("aaaa") == 0.0


def test_uniform_four_symbols_two_bits():
    assert char_entropy("abcd") == pytest.approx(2.0)
    assert char_entropy("aabbccdd") == pytest.approx(2.0)


def test_two_equal_symbols_one_bit():
    assert char_entropy("ab") == pytest.approx(1.0)


def test_skewed_less_than_uniform():
    assert char_entropy("aaab") < char_entropy("abcd")


def test_ignore_case():
    assert char_entropy("Aa", ignore_case=True) == 0.0
    assert char_entropy("Aa") == pytest.approx(1.0)


def test_word_entropy():
    assert word_entropy("a b a b") == pytest.approx(1.0)
    assert word_entropy("same same same") == 0.0


def test_tokenize_words():
    assert tokenize_words("Hello, WORLD! it's 42.") == [
        "hello", "world", "it's", "42"]


def test_max_entropy():
    assert max_entropy(1) == 0.0
    assert max_entropy(8) == pytest.approx(3.0)


def test_perplexity():
    assert perplexity_from_entropy(3) == pytest.approx(8.0)
    assert char_perplexity("abcd") == pytest.approx(4.0)
    assert word_perplexity("a b c d") == pytest.approx(4.0)


def test_redundancy_uniform_is_zero():
    assert redundancy("abcd") == pytest.approx(0.0)
    assert redundancy("a b c d", level="word") == pytest.approx(0.0)


def test_redundancy_single_symbol_is_one():
    assert redundancy("aaaa") == 1.0
    assert 0.0 < redundancy("aaab") < 1.0


def test_entropy_base_e_is_nats():
    assert char_entropy("ab", base=math.e) == pytest.approx(math.log(2))


def test_entropy_from_counts_ignores_zeros():
    assert entropy_from_counts([1, 1, 0]) == pytest.approx(1.0)


def test_analyze_text_fields():
    profile = analyze_text("the cat sat on the mat")
    assert profile["length_words"] == 6
    assert profile["distinct_words"] == 5
    assert profile["most_common_word"] == ("the", 2)
    assert profile["char_entropy"] <= profile["char_max_entropy"]


def test_compare_texts_sorted_by_char_entropy():
    rows = compare_texts({"rep": "aaaa aaaa", "varied": "abcd efgh"})
    assert [r["name"] for r in rows] == ["varied", "rep"]


def test_compare_texts_list_input():
    rows = compare_texts(["hello world", "aaaa bbbb"])
    assert {r["name"] for r in rows} == {"text_1", "text_2"}


def test_empty_text_raises():
    with pytest.raises(ValueError, match="empty"):
        char_entropy("")


def test_word_entropy_no_words_raises():
    with pytest.raises(ValueError, match="at least one word"):
        word_entropy("!!! ???")


def test_non_string_raises():
    with pytest.raises(ValueError, match="must be a string"):
        char_entropy(123)


def test_bad_base_and_level_raise():
    with pytest.raises(ValueError, match="base"):
        char_entropy("ab", base=1)
    with pytest.raises(ValueError, match="level"):
        redundancy("ab", level="sentence")


def test_bad_counts_raise():
    with pytest.raises(ValueError):
        entropy_from_counts([])
    with pytest.raises(ValueError):
        entropy_from_counts([1, -1])
    with pytest.raises(ValueError):
        max_entropy(0)
