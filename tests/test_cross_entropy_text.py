"""Tests for cross_entropy_text.cross_entropy_text."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cross_entropy_text.cross_entropy_text import (
    BigramModel, compare_corpora, tokenize,
)

SPORTS = ("the team won the match and the fans cheered the goal "
          "the coach praised the team after the match")
COOKING = ("add the flour and stir the mixture then bake the cake "
           "in the oven until the top is golden")


def test_tokenize():
    assert tokenize("The Cat's 9 lives!") == ["the", "cat's", "9", "lives"]
    with pytest.raises(TypeError):
        tokenize(None)


def test_probabilities_sum_to_one_over_vocab():
    model = BigramModel(alpha=1.0).train("a b a c a b")
    total = sum(model.probability("a", w) for w in model.vocab)
    assert total == pytest.approx(1.0)


def test_known_probability_laplace():
    # Corpus "a b a b": P(b|a) = (2+1)/(2+2) = 0.75 (vocab {a,b})
    model = BigramModel(alpha=1.0).train("a b a b")
    assert model.probability("a", "b") == pytest.approx(0.75)
    assert model.probability("a", "a") == pytest.approx(0.25)


def test_known_probability_no_smoothing():
    model = BigramModel(alpha=0.0).train("a b a b")
    assert model.probability("a", "b") == 1.0
    assert model.probability("b", "b") == 0.0


def test_unseen_context_uniform():
    model = BigramModel(alpha=1.0).train("a b c")
    assert model.probability("zzz", "a") == pytest.approx(1 / 3)
    assert BigramModel(alpha=0.0).train("a b c").probability("zzz", "a") == 0.0


def test_perplexity_is_two_to_entropy():
    model = BigramModel().train(SPORTS)
    text = "the team won"
    assert model.perplexity(text) == pytest.approx(
        2.0 ** model.cross_entropy(text))
    assert model.perplexity(text) >= 1.0
    assert model.cross_entropy(text) >= 0.0


def test_familiar_text_scores_lower():
    model = BigramModel().train(SPORTS)
    familiar = model.cross_entropy("the team won the match")
    foreign = model.cross_entropy("stir the flour mixture gently")
    assert familiar < foreign


def test_repetitive_text_low_perplexity():
    model = BigramModel(alpha=0.1).train("a b a b a b a b a b")
    assert model.perplexity("a b a b") < 1.5


def test_no_smoothing_unseen_is_infinite():
    model = BigramModel(alpha=0.0).train("a b a b")
    assert math.isinf(model.cross_entropy("a a"))
    assert math.isinf(model.perplexity("a a"))
    assert model.log_probability("a a") == -math.inf


def test_smoothing_keeps_finite():
    model = BigramModel(alpha=1.0).train("a b a b")
    assert math.isfinite(model.cross_entropy("zzz yyy xxx"))


def test_more_training_data_helps():
    small = BigramModel().train("the cat sat")
    big = BigramModel().train("the cat sat " * 20)
    assert big.cross_entropy("the cat sat") < small.cross_entropy("the cat sat")


def test_compare_corpora_picks_matching_domain():
    result = compare_corpora(SPORTS, COOKING, "the team won the match")
    assert result["better"] == "a"
    assert result["a"]["perplexity"] < result["b"]["perplexity"]
    flipped = compare_corpora(COOKING, SPORTS, "the team won the match")
    assert flipped["better"] == "b"


def test_compare_corpora_tie():
    result = compare_corpora(SPORTS, SPORTS, "the team won")
    assert result["better"] == "tie"


def test_train_accepts_token_list_and_chains():
    model = BigramModel().train(["One", "two", "one"])
    assert model.vocab == {"one", "two"}
    assert model.vocab_size == 2
    assert model.cross_entropy(["one", "two"]) >= 0


def test_validation_errors():
    with pytest.raises(ValueError):
        BigramModel(alpha=-1)
    with pytest.raises(TypeError):
        BigramModel(alpha="one")
    with pytest.raises(ValueError):
        BigramModel().train("")
    with pytest.raises(ValueError):
        BigramModel().train("the cat").cross_entropy("")
    with pytest.raises(ValueError):
        BigramModel().probability("a", "b")  # untrained
    with pytest.raises(TypeError):
        BigramModel().train([1, 2])
