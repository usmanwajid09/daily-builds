"""Tests for question_answer_retrieval.model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from question_answer_retrieval.model import (
    DEMO_QUESTIONS,
    FAQ_CORPUS,
    RetrievalQA,
    tokenize,
)


def _qa():
    return RetrievalQA()


def test_tokenize_removes_stopwords():
    assert tokenize("What is Python?") == ["python"]


def test_tokenize_rejects_empty():
    with pytest.raises(ValueError):
        tokenize("what is")


def test_python_question_matches_python_faq():
    question, answer, score = _qa().answer(
        "What is Python used for?", top_n=1)[0]
    assert question == "What is Python?"
    assert "programming language" in answer
    assert 0 < score <= 1


def test_numpy_question_matches_install_faq():
    question, answer, score = _qa().answer(
        "How can I install numpy?", top_n=1)[0]
    assert question == "How do I install numpy?"
    assert "pip install numpy" in answer
    assert score > 0.5


def test_overfitting_question_matches_overfitting_faq():
    question, answer, score = _qa().answer(
        "What does overfitting mean?", top_n=1)[0]
    assert question == "What is overfitting?"
    assert "training data" in answer


def test_demo_questions_all_match_the_right_faq():
    qa = _qa()
    expected = ["What is Python?", "How do I install numpy?",
                "What is overfitting?"]
    for demo_question, expected_faq in zip(DEMO_QUESTIONS, expected):
        assert qa.answer(demo_question, top_n=1)[0][0] == expected_faq


def test_results_sorted_by_descending_score():
    results = _qa().answer("machine learning model training", top_n=3)
    scores = [score for _q, _a, score in results]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 1 for score in scores)


def test_top_n_limits_results():
    assert len(_qa().answer("python", top_n=1)) == 1


def test_top_n_must_be_positive():
    with pytest.raises(ValueError):
        _qa().answer("python", top_n=0)


def test_unrelated_question_returns_nothing():
    assert _qa().answer("zxqv wjkl", top_n=3) == []


def test_empty_faqs_rejected():
    with pytest.raises(ValueError):
        RetrievalQA([])


def test_faq_count_matches_corpus():
    assert _qa().num_docs == len(FAQ_CORPUS) == 8
