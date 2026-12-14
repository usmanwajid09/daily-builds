"""Tests for lexical_diversity_analyzer.lexical_diversity_analyzer."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lexical_diversity_analyzer.lexical_diversity_analyzer import (
    analyze_lexical_diversity,
    herdans_c,
    mtld,
    tokenize,
    type_token_ratio,
    vocd_d,
    yules_k,
)

VARIED = (
    "the old lighthouse keeper climbed the narrow spiral stairs each "
    "evening to light the great lamp above the harbour while fishing "
    "boats returned through silver mist and gulls circled overhead "
    "calling across the darkening water toward distant cliffs"
)
REPETITIVE = "the cat sat on the mat and the cat sat on the mat " * 6


def test_tokenize_lowercases():
    assert tokenize("The Cat sat.") == ["the", "cat", "sat"]


def test_ttr_known_values():
    assert type_token_ratio("a b c d") == pytest.approx(1.0)
    assert type_token_ratio("a a a a") == pytest.approx(0.25)
    assert type_token_ratio("the cat sat on the mat") == pytest.approx(5 / 6)


def test_mtld_all_same_word():
    # TTR hits 1/2 <= 0.72 every two tokens: 5 factors, MTLD = 10/5 = 2.
    assert mtld(" ".join(["cat"] * 10)) == pytest.approx(2.0)


def test_mtld_all_unique_equals_length():
    words = [f"word{i}" for i in range(10)]
    # tokenize strips digits, so pass pre-tokenized distinct tokens.
    assert mtld(words) == pytest.approx(10.0)


def test_mtld_varied_beats_repetitive():
    assert mtld(VARIED) > mtld(REPETITIVE)


def test_vocd_deterministic_with_seed():
    assert vocd_d(VARIED, seed=7) == vocd_d(VARIED, seed=7)


def test_vocd_varied_beats_repetitive():
    assert vocd_d(VARIED) > vocd_d(REPETITIVE)


def test_yules_k_known_value():
    # S1 = 3, S2 = 2^2 + 1^2 = 5, K = 10^4 * (5 - 3) / 9.
    assert yules_k("a a b") == pytest.approx(1e4 * 2 / 9)


def test_yules_k_zero_when_all_unique():
    assert yules_k("a b c d") == pytest.approx(0.0)


def test_yules_k_repetitive_higher():
    assert yules_k(REPETITIVE) > yules_k(VARIED)


def test_herdans_c_known_values():
    assert herdans_c("a b c d") == pytest.approx(1.0)
    assert herdans_c("a a a a") == pytest.approx(0.0)
    assert herdans_c("a a b") == pytest.approx(math.log(2) / math.log(3))


def test_analyze_structure():
    result = analyze_lexical_diversity(VARIED)
    assert result["tokens"] == len(tokenize(VARIED))
    assert result["types"] <= result["tokens"]
    assert 0 < result["ttr"] <= 1
    assert result["mtld"] > 0
    assert result["vocd_d"] > 0
    assert 0 <= result["herdans_c"] <= 1


def test_empty_text_raises():
    with pytest.raises(ValueError):
        type_token_ratio("")
    with pytest.raises(ValueError):
        analyze_lexical_diversity("   ")


def test_too_short_for_vocd_and_analyze():
    with pytest.raises(ValueError):
        vocd_d("one two three")
    with pytest.raises(ValueError):
        analyze_lexical_diversity("one two three four five")


def test_invalid_mtld_threshold_raises():
    with pytest.raises(ValueError):
        mtld(VARIED, threshold=1.0)
    with pytest.raises(ValueError):
        mtld(VARIED, threshold=0.0)


def test_invalid_trials_raises():
    with pytest.raises(ValueError):
        vocd_d(VARIED, trials=0)
