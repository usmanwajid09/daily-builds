"""Tests for the clickbait headline detector."""

import pytest

from clickbait_detector.detector import (
    CLICKBAIT,
    NOT_CLICKBAIT,
    ClickbaitDetector,
    DATASET,
    evaluate,
    extract_features,
    predict,
    predict_proba,
    split_dataset,
    train,
)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def test_extract_features_detects_superlative_and_number():
    feats = extract_features("7 Amazing Ways to Save Money Fast!")
    assert feats["has_superlative"] == 1
    assert feats["has_number"] == 1
    assert feats["digit_count"] == 1
    assert feats["is_listicle"] == 1
    assert feats["has_exclamation"] == 1
    assert feats["exclamation_count"] == 1


def test_extract_features_detects_second_person_and_question():
    feats = extract_features("Why Does Your Phone Die So Fast?")
    assert feats["has_question_word"] == 1
    assert feats["has_question_mark"] == 1
    assert feats["has_second_person"] == 1
    assert feats["second_person_count"] == 1


def test_extract_features_detects_clickbait_phrase():
    feats = extract_features("You Won't Believe This One Trick")
    assert feats["has_clickbait_phrase"] == 1
    assert feats["clickbait_phrase_count"] >= 2  # "you won't believe" + "this one trick"
    assert feats["has_vague_demonstrative"] == 1


def test_extract_features_plain_headline_has_no_clickbait_signals():
    feats = extract_features("City Council Approves Budget for Road Repairs")
    assert feats["has_superlative"] == 0
    assert feats["has_number"] == 0
    assert feats["has_clickbait_phrase"] == 0
    assert feats["has_exclamation"] == 0
    assert feats["has_second_person"] == 0
    assert feats["has_question_mark"] == 0


def test_extract_features_counts_caps_words():
    feats = extract_features("BREAKING NEWS: Local Team Wins Big")
    assert feats["has_caps_word"] == 1
    assert feats["caps_word_count"] == 2  # BREAKING and NEWS


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

def test_extract_features_rejects_empty_headline():
    with pytest.raises(ValueError, match="empty"):
        extract_features("   ")


def test_extract_features_rejects_non_string():
    with pytest.raises(TypeError, match="must be a string"):
        extract_features(123)
    with pytest.raises(TypeError, match="must be a string"):
        extract_features(None)


def test_predict_rejects_empty_headline():
    with pytest.raises(ValueError):
        predict("")


# ---------------------------------------------------------------------------
# Dataset and split
# ---------------------------------------------------------------------------

def test_dataset_is_balanced_and_split_is_deterministic():
    assert len(DATASET) == 50
    labels = [y for _, y in DATASET]
    assert labels.count(CLICKBAIT) == 25
    assert labels.count(NOT_CLICKBAIT) == 25
    train_a, test_a = split_dataset()
    train_b, test_b = split_dataset()
    assert train_a == train_b and test_a == test_b
    assert len(train_a) == 40 and len(test_a) == 10
    assert len(set(train_a) & set(test_a)) == 0


# ---------------------------------------------------------------------------
# Training / prediction
# ---------------------------------------------------------------------------

def test_train_and_predict_clickbait_vs_plain():
    model = train()
    assert model.predict("You Won't Believe What Happened Next!") == CLICKBAIT
    assert model.predict("City Council Approves Budget for Road Repairs") == NOT_CLICKBAIT


def test_predict_proba_sums_to_one_and_agrees_with_predict():
    model = train()
    headline = "10 Secrets Doctors Don't Want You to Know!"
    probs = predict_proba(headline, model=model)
    assert set(probs) == {CLICKBAIT, NOT_CLICKBAIT}
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert 0.0 <= probs[CLICKBAIT] <= 1.0
    assert predict(headline, model=model) == max(probs, key=probs.get)


def test_untrained_model_raises():
    model = ClickbaitDetector()
    with pytest.raises(ValueError, match="not trained"):
        model.predict("Some headline here")


def test_model_fit_rejects_mismatched_lengths():
    model = ClickbaitDetector()
    with pytest.raises(ValueError, match="same length"):
        model.fit(["headline one"], [CLICKBAIT, NOT_CLICKBAIT])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_evaluate_returns_sane_metrics():
    model = train()
    metrics = evaluate(model)
    assert metrics["n"] == 10
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"] == 10
    # A feature-based model should beat chance on this data.
    assert metrics["accuracy"] >= 0.6


def test_evaluate_counts_are_consistent_with_predictions():
    model = train()
    _, test_set = split_dataset()
    headlines = [h for h, _ in test_set]
    labels = [y for _, y in test_set]
    metrics = model.evaluate(headlines, labels)
    tp = sum(1 for h, y in zip(headlines, labels)
             if model.predict(h) == CLICKBAIT and y == CLICKBAIT)
    assert metrics["tp"] == tp
