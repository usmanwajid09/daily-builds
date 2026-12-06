"""Tests for language_model_char (character n-gram LM, add-k smoothing)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from language_model_char import CharNGramLM

TEXT = "the cat sat on the mat. the dog sat on the rug. " * 3


def _fitted(n=3, k=0.1):
    lm = CharNGramLM(n=n, k=k)
    lm.fit(TEXT)
    return lm


def test_fit_marks_fitted_and_vocab():
    lm = _fitted()
    assert lm.is_fitted
    assert lm.vocab_size > 10
    assert "t" in lm.vocab and " " in lm.vocab


def test_seen_context_beats_unseen():
    lm = _fitted()
    assert lm.prob("th", "e") > 0.8
    assert lm.prob("th", "z") < 0.01


def test_probabilities_sum_to_one():
    lm = _fitted()
    total = sum(lm.prob("th", ch) for ch in lm.vocab)
    assert total == pytest.approx(1.0, abs=1e-9)


def test_unseen_char_still_gets_nonzero_probability():
    lm = _fitted()
    assert 0 < lm.prob("th", "z") < 0.05


def test_backoff_for_unseen_context():
    lm = _fitted()
    p = lm.prob("zz", "e")  # "zz" never occurs as a context
    assert 0 < p < 1


def test_seen_text_has_lower_perplexity_than_gibberish():
    lm = _fitted()
    assert lm.perplexity("the cat sat on the mat") < lm.perplexity("zqxj wkvb prmt")


def test_perplexity_is_at_least_one():
    lm = _fitted()
    assert lm.perplexity("the cat") >= 1.0


def test_log_prob_negative_and_finite():
    lm = _fitted()
    value = lm.log_prob("the cat")
    assert value < 0 and math.isfinite(value)


def test_sample_is_deterministic_with_seed():
    lm = _fitted()
    assert lm.sample(40, seed=7) == lm.sample(40, seed=7)
    assert lm.sample(40, seed=7) != lm.sample(40, seed=8)


def test_sample_respects_length_and_start():
    lm = _fitted()
    out = lm.sample(20, seed=4, start="the ")
    assert out.startswith("the ")
    assert len(out) <= 24  # start + at most 20 generated chars


def test_sample_never_contains_start_marker():
    lm = _fitted()
    for seed in range(5):
        assert "\x02" not in lm.sample(60, seed=seed, start="the ")


def test_sample_zero_length_returns_start_only():
    lm = _fitted()
    assert lm.sample(0, start="the ") == "the "


def test_bigram_model_works():
    lm = _fitted(n=2)
    assert lm.prob("t", "h") > lm.prob("t", "z")
    assert lm.perplexity("the cat") < lm.perplexity("zqxj")


def test_unigram_model_works():
    lm = _fitted(n=1)
    assert lm.prob("", "e") > 0
    assert lm.perplexity("the") < lm.perplexity("zzz")


def test_invalid_n_raises():
    with pytest.raises(ValueError, match="n must be >= 1"):
        CharNGramLM(n=0)


def test_invalid_k_raises():
    with pytest.raises(ValueError, match="k .* must be > 0"):
        CharNGramLM(n=3, k=0)


def test_empty_fit_text_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        CharNGramLM().fit("")


def test_non_string_fit_raises():
    with pytest.raises(TypeError, match="must be a string"):
        CharNGramLM().fit(123)


def test_prob_before_fit_raises():
    with pytest.raises(RuntimeError, match="not been fitted"):
        CharNGramLM().prob("th", "e")


def test_perplexity_empty_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        _fitted().perplexity("")


def test_negative_sample_length_raises():
    with pytest.raises(ValueError, match="length must be >= 0"):
        _fitted().sample(-1)


def test_single_char_must_be_length_one():
    with pytest.raises(ValueError, match="single character"):
        _fitted().prob("th", "ab")
