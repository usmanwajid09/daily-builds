"""Tests for pos_tagger_hmm (HMM POS tagger, Viterbi decoding)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from pos_tagger_hmm import POSTaggerHMM, tag, TRAINING_CORPUS, TAGSET


@pytest.fixture(scope="module")
def tagger():
    return POSTaggerHMM()


def test_classic_sentence(tagger):
    result = tagger.tag("The quick brown fox jumps over the lazy dog.")
    assert result == [
        ("The", "DET"), ("quick", "ADJ"), ("brown", "ADJ"), ("fox", "NOUN"),
        ("jumps", "VERB"), ("over", "PREP"), ("the", "DET"), ("lazy", "ADJ"),
        ("dog", "NOUN"), (".", "PUNCT"),
    ]


def test_output_shape_and_tagset(tagger):
    result = tagger.tag("She reads a book.")
    assert len(result) == 5
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in result)
    assert all(t in TAGSET for _, t in result)


def test_list_input(tagger):
    result = tagger.tag(["The", "cat", "sat", "."])
    assert [t for _, t in result] == ["DET", "NOUN", "VERB", "PUNCT"]


def test_question_punctuation(tagger):
    result = tagger.tag("Can you help me?")
    assert result[-1] == ("?", "PUNCT")
    assert result[0][1] == "VERB"


def test_adverb_and_number(tagger):
    result = tagger.tag("They quickly ran to the house.")
    assert ("quickly", "ADV") in result
    result = tagger.tag("I saw ten birds.")
    assert ("ten", "NUM") in result


def test_unseen_adverb_suffix_ly(tagger):
    # "silently" is not in the training corpus; -ly should give ADV.
    result = tagger.tag("She silently waited.")
    assert result[1] == ("silently", "ADV")


def test_unseen_noun_suffix_tion(tagger):
    # "celebration" is not in the corpus; -tion should give NOUN.
    result = tagger.tag("The celebration lasted.")
    assert result[1] == ("celebration", "NOUN")


def test_unseen_verb_suffix_ed(tagger):
    # "enchanted" is not in the corpus; -ed should give VERB.
    result = tagger.tag("The wizard enchanted the dragon.")
    assert result[2] == ("enchanted", "VERB")


def test_unseen_digits_are_numbers(tagger):
    result = tagger.tag("I bought 42 tickets.")
    assert result[2] == ("42", "NUM")


def test_training_corpus_accuracy(tagger):
    # Viterbi should recover the great majority of training tags.
    assert tagger.accuracy(TRAINING_CORPUS) >= 0.9


def test_accuracy_empty_raises(tagger):
    with pytest.raises(ValueError):
        tagger.accuracy([])


def test_empty_sentence_raises(tagger):
    with pytest.raises(ValueError):
        tagger.tag("")
    with pytest.raises(ValueError):
        tagger.tag([])
    with pytest.raises(ValueError):
        tagger.tag("   ")


def test_bad_input_types(tagger):
    with pytest.raises(TypeError):
        tagger.tag(123)
    with pytest.raises(TypeError):
        tagger.tag(["The", 5])


def test_empty_corpus_raises():
    with pytest.raises(ValueError):
        POSTaggerHMM(corpus=[])


def test_module_level_tag_function():
    result = tag("The cat sat.")
    assert [t for _, t in result] == ["DET", "NOUN", "VERB", "PUNCT"]


def test_corpus_covers_all_tags():
    seen = {t for sentence in TRAINING_CORPUS for _, t in sentence}
    assert seen == set(TAGSET)
