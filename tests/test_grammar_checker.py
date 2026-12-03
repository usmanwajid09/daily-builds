import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for grammar_checker.checker."""

import pytest

from grammar_checker.checker import check_text, count_issues

ERROR_TEXT = (
    "he have a cat.  I saw dog in the park!! "
    "the the dog ran fast. she go to school every day. "
    "it was sunny. the birds sang."
)

CLEAN_TEXT = (
    "He has a cat. I saw the dog in the park. "
    "The dog ran fast. She goes to school every day. "
    "It was sunny. The birds sang."
)


def _rules(issues):
    return {issue["rule"] for issue in issues}


def test_demo_error_text_finds_nine_issues():
    assert count_issues(ERROR_TEXT) == 9


def test_demo_error_text_covers_all_six_rules():
    assert _rules(check_text(ERROR_TEXT)) == {
        "double-word",
        "subject-verb agreement",
        "missing article",
        "repeated punctuation",
        "double space",
        "capitalisation",
    }


def test_clean_text_has_zero_issues():
    assert check_text(CLEAN_TEXT) == []
    assert count_issues(CLEAN_TEXT) == 0


def test_double_word():
    issues = check_text("I saw the the cat.")
    assert len(issues) == 1
    assert issues[0]["rule"] == "double-word"
    assert "the" in issues[0]["message"]


def test_subject_verb_he_have():
    issues = check_text("He have a cat.")
    assert any(i["rule"] == "subject-verb agreement" for i in issues)
    assert any("has" in i["suggestion"] for i in issues)


def test_subject_verb_she_go_suggests_goes():
    issues = check_text("She go to school.")
    assert len(issues) == 1
    assert "goes" in issues[0]["suggestion"]


def test_subject_verb_they_is():
    issues = check_text("They is ready.")
    assert any(i["rule"] == "subject-verb agreement" for i in issues)


def test_correct_agreement_passes():
    assert check_text("He has a cat. They are ready. I was there.") == []


def test_missing_article():
    issues = check_text("I saw dog in the park.")
    assert len(issues) == 1
    assert issues[0]["rule"] == "missing article"
    assert "a dog" in issues[0]["suggestion"]


def test_article_present_passes():
    assert check_text("I saw the dog in the park.") == []
    assert check_text("I saw a dog in the park.") == []


def test_repeated_punctuation():
    issues = check_text("Wow!! That is great.")
    assert any(i["rule"] == "repeated punctuation" for i in issues)


def test_ellipsis_is_not_flagged():
    assert check_text("He paused... then left.") == []


def test_double_space():
    issues = check_text("Hello  world.")
    assert len(issues) == 1
    assert issues[0]["rule"] == "double space"


def test_capitalisation_after_period():
    issues = check_text("It was sunny. the birds sang.")
    assert len(issues) == 1
    assert issues[0]["rule"] == "capitalisation"
    assert issues[0]["position"] == 14


def test_issues_sorted_by_position():
    issues = check_text(ERROR_TEXT)
    positions = [i["position"] for i in issues]
    assert positions == sorted(positions)


def test_issue_dict_shape():
    issue = check_text("the the cat.")[0]
    assert set(issue) == {"rule", "position", "message", "suggestion"}
    assert isinstance(issue["position"], int)


def test_rejects_empty_text():
    with pytest.raises(ValueError):
        check_text("")


def test_rejects_non_string():
    with pytest.raises(TypeError):
        check_text(42)
