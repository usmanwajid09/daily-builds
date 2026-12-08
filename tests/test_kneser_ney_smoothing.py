"""Tests for kneser_ney_smoothing.kneser_ney."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from kneser_ney_smoothing.kneser_ney import CORPUS, END, START, KneserNeyBigram, tokenize


@pytest.fixture()
def model():
    return KneserNeyBigram(CORPUS)


def test_tokenize():
    assert tokenize("The Cat, sat!") == ["the", "cat", "sat"]
    with pytest.raises(ValueError):
        tokenize("!!!")
    with pytest.raises(TypeError):
        tokenize(3)


def test_distribution_sums_to_one(model):
    for context in ("the", "cat", START, "unseen-context"):
        assert sum(model.distribution(context).values()) == pytest.approx(1.0)


def test_seen_bigram_beats_unseen(model):
    assert model.probability("cat", "the") > model.probability("sat", "the") > 0


def test_unseen_bigram_gets_continuation_mass(model):
    # "sat" never follows "the", but is a known word: KN gives it > 0.
    assert model.probability("sat", "the") > 0
    assert model.continuation_probability("sat") > 0


def test_unseen_context_falls_back_to_continuation(model):
    assert model.probability("cat", "zebra") == pytest.approx(
        model.continuation_probability("cat"))


def test_oov_and_start_probability_zero(model):
    assert model.probability("zebra", "the") == 0.0
    assert model.probability(START, "the") == 0.0
    assert model.continuation_probability("zebra") == 0.0


def test_continuation_probability_formula():
    m = KneserNeyBigram(["a b", "c b", "a d"])
    # distinct bigrams: <s>a <s>c a-b c-b a-d b-</s> d-</s> = 7
    # b has 2 distinct predecessors (a, c)
    assert m.continuation_probability("b") == pytest.approx(2 / 7)


def test_probability_formula():
    m = KneserNeyBigram(["a b", "a b", "a c"], discount=0.5)
    # c(a)=3, distinct successors {b,c}=2, lambda=0.5*2/3=1/3
    # P_cont(b): predecessors {a} / 5 distinct bigrams = 0.2
    expected = (2 - 0.5) / 3 + (1 / 3) * 0.2
    assert m.probability("b", "a") == pytest.approx(expected)


def test_perplexity_finite_and_better_on_training(model):
    train_pp = model.perplexity(CORPUS)
    assert 1.0 < train_pp < len(model.vocabulary)
    assert model.perplexity(["dog cat mat rug the a"]) > train_pp


def test_perplexity_oov_is_inf(model):
    assert model.perplexity(["the zebra sat"]) == float("inf")
    assert model.sentence_log_probability("the zebra") == float("-inf")


def test_sentence_log_probability_negative(model):
    assert model.sentence_log_probability("the cat sat on the mat") < 0


def test_generate_greedy_deterministic(model):
    first = model.generate()
    assert first == model.generate()
    assert 1 <= len(first) <= 20
    assert END not in first and START not in first
    assert all(w in model.vocabulary for w in first)


def test_generate_respects_max_tokens(model):
    assert len(model.generate(max_tokens=2)) <= 2


def test_train_on_token_sequences_and_more_data():
    m = KneserNeyBigram([["a", "b"]])
    m.train([["a", "c"]])
    assert m.probability("b", "a") > 0
    assert m.probability("c", "a") > 0


def test_validation():
    with pytest.raises(ValueError):
        KneserNeyBigram(CORPUS, discount=1.0)
    with pytest.raises(ValueError):
        KneserNeyBigram(CORPUS, discount=-0.1)
    with pytest.raises(ValueError):
        KneserNeyBigram([])
    with pytest.raises(TypeError):
        KneserNeyBigram("the cat sat")
    with pytest.raises(ValueError):
        KneserNeyBigram().probability("cat", "the")
    with pytest.raises(ValueError):
        KneserNeyBigram(CORPUS).generate(max_tokens=0)
    with pytest.raises(ValueError):
        KneserNeyBigram(CORPUS).perplexity([])
