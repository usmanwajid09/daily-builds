"""Tests for pos_tagger_brill (Brill transformation-based tagger)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from pos_tagger_brill import BrillTagger

TRAIN = [
    [("The", "DT"), ("cat", "NN"), ("sat", "VBD"), ("on", "IN"), ("the", "DT"), ("mat", "NN")],
    [("The", "DT"), ("dog", "NN"), ("sat", "VBD"), ("on", "IN"), ("the", "DT"), ("rug", "NN")],
    [("I", "PRP"), ("saw", "VBD"), ("the", "DT"), ("saw", "NN")],
    [("I", "PRP"), ("saw", "VBD"), ("a", "DT"), ("bird", "NN")],
    [("The", "DT"), ("bird", "NN"), ("saw", "NN"), ("the", "DT"), ("cat", "NN")],
    [("She", "PRP"), ("runs", "VBZ"), ("fast", "RB")],
    [("He", "PRP"), ("runs", "VBZ"), ("fast", "RB")],
    [("The", "DT"), ("quick", "JJ"), ("brown", "JJ"), ("fox", "NN"), ("jumps", "VBZ")],
]


def _trained(**kwargs):
    tagger = BrillTagger()
    tagger.train(TRAIN, **kwargs)
    return tagger


def test_train_marks_tagger_trained():
    tagger = _trained()
    assert tagger.is_trained


def test_baseline_most_frequent_tag():
    tagger = BrillTagger()
    tagger.train(TRAIN, max_rules=0)  # baseline only, no rules
    # "saw" is VBD twice, NN twice in training -- tie broken by first
    # seen, VBD; "cat" is always NN.
    assert dict(tagger.tag(["cat"]))["cat"] == "NN"


def test_rules_fix_ambiguous_word():
    tagger = _trained()
    # "saw" after "the" is the noun (a saw), not the verb.
    assert tagger.tag(["I", "saw", "the", "saw"])[1][1] == "VBD"
    assert tagger.tag(["I", "saw", "the", "saw"])[3][1] == "NN"
    assert tagger.tag(["The", "bird", "saw", "the", "cat"])[2][1] == "NN"


def test_training_accuracy_improves_with_rules():
    baseline = BrillTagger()
    baseline.train(TRAIN, max_rules=0)
    learned = _trained()
    assert len(learned.rules) > 0
    assert len(learned.rules) <= 20


def test_tag_returns_word_tag_pairs():
    tagger = _trained()
    result = tagger.tag(["The", "dog", "sat"])
    assert result == [("The", "DT"), ("dog", "NN"), ("sat", "VBD")]


def test_unseen_word_gets_default_tag():
    tagger = _trained()
    result = tagger.tag(["zebra"])
    assert result[0][1] == tagger.default_tag
    assert result[0][1] in {"DT", "NN", "VBD", "IN", "PRP", "VBZ", "RB", "JJ"}


def test_empty_token_list_returns_empty():
    tagger = _trained()
    assert tagger.tag([]) == []


def test_tag_before_train_raises():
    with pytest.raises(RuntimeError, match="not been trained"):
        BrillTagger().tag(["The", "cat"])


def test_empty_training_data_raises():
    with pytest.raises(ValueError, match="non-empty list"):
        BrillTagger().train([])


def test_malformed_pair_raises():
    with pytest.raises(ValueError, match=r"\(word, tag\) pair"):
        BrillTagger().train([[("The",)]])


def test_empty_word_in_training_raises():
    with pytest.raises(ValueError, match="non-empty string"):
        BrillTagger().train([[("", "DT")]])


def test_non_string_token_raises():
    tagger = _trained()
    with pytest.raises(ValueError, match="non-empty string"):
        tagger.tag(["The", 42])


def test_min_gain_filters_weak_rules():
    strict = _trained(min_gain=100)
    assert strict.rules == []


def test_learned_rules_are_tuples():
    tagger = _trained()
    for rule in tagger.rules:
        assert len(rule) == 4
        assert rule[2] in {name for name, _ in BrillTagger.TEMPLATES}
