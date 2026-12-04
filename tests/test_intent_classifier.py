"""Tests for intent_classifier.classifier (TF-IDF + Naive Bayes)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from intent_classifier.classifier import (
    INTENTS,
    TRAINING_DATA,
    IntentClassifier,
    TfidfVectorizer,
    predict,
    predict_proba,
    tokenize,
    train,
)


def _training_texts_labels():
    texts, labels = [], []
    for intent, examples in TRAINING_DATA.items():
        texts.extend(examples)
        labels.extend([intent] * len(examples))
    return texts, labels


def test_known_utterances_classified():
    assert predict("hello") == "greeting"
    assert predict("where is my order") == "order_status"
    assert predict("i want a refund") == "refund"
    assert predict("what are your opening hours") == "hours"
    assert predict("goodbye") == "goodbye"


def test_unseen_utterances_classified():
    assert predict("hi, can you track my delivery") == "order_status"
    assert predict("please give me my money back") == "refund"
    assert predict("when do you close") == "hours"
    assert predict("good morning") == "greeting"
    assert predict("see you soon") == "goodbye"


def test_predict_proba_sums_to_one():
    probs = predict_proba("where is my package")
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert set(probs) == set(INTENTS)
    assert probs["order_status"] == max(probs.values())
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_training_accuracy_high():
    texts, labels = _training_texts_labels()
    classifier = train()
    assert classifier.score(texts, labels) >= 0.95


def test_case_and_punctuation_insensitive():
    assert predict("HELLO!!!") == "greeting"
    assert predict("Where Is My Order?") == "order_status"


def test_unknown_words_fall_back_to_priors():
    # No known words: prediction still returns a valid intent.
    assert predict("zebra quantum") in INTENTS


def test_empty_text_raises():
    with pytest.raises(ValueError, match="at least one word"):
        predict("   ")
    with pytest.raises(ValueError, match="at least one word"):
        predict("!!!")


def test_non_string_raises():
    with pytest.raises(TypeError):
        predict(123)


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]
    assert tokenize("don't stop") == ["don't", "stop"]


def test_tfidf_vectorizer_shapes():
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(["the cat sat", "the dog ran"])
    assert matrix.shape == (2, len(vectorizer.vocabulary_))
    assert len(vectorizer.vocabulary_) == 5  # the, cat, sat, dog, ran
    # L2-normalised rows have unit norm.
    import numpy as np
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_unfitted_vectorizer_raises():
    with pytest.raises(ValueError, match="not fitted"):
        TfidfVectorizer().transform(["hello"])


def test_custom_training_data():
    classifier = train({
        "greeting": ["hey", "hello there", "good morning"],
        "goodbye": ["bye", "see you", "good night"],
    })
    assert classifier.predict("hey") == "greeting"
    assert classifier.predict("bye now") == "goodbye"


def test_mismatched_texts_labels_raises():
    with pytest.raises(ValueError, match="same length"):
        IntentClassifier().fit(["hello"], ["greeting", "goodbye"])


def test_unknown_intent_label_raises():
    with pytest.raises(ValueError, match="unknown intent"):
        IntentClassifier().fit(["hello"], ["smalltalk"])


def test_non_positive_alpha_raises():
    with pytest.raises(ValueError, match="alpha must be positive"):
        IntentClassifier(alpha=0)
