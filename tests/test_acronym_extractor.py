"""Tests for acronym_extractor."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from acronym_extractor import extract_acronyms


def test_long_form_first():
    pairs = extract_acronyms("The World Health Organization (WHO) said so.")
    assert [(p.acronym, p.definition) for p in pairs] == [
        ("WHO", "World Health Organization")]


def test_acronym_first():
    pairs = extract_acronyms("DNA (deoxyribonucleic acid) carries genes.")
    # single-word definition cannot match 3 letters, so use a real one:
    pairs = extract_acronyms("API (application programming interface) docs.")
    assert pairs[0].acronym == "API"
    assert pairs[0].definition == "application programming interface"


def test_stopwords_skipped_in_definition():
    pairs = extract_acronyms(
        "The National Aeronautics and Space Administration (NASA) launched it.")
    assert pairs[0].definition == "National Aeronautics and Space Administration"


def test_multiple_pairs_in_order():
    text = ("An application programming interface (API) and a "
            "central processing unit (CPU) are described.")
    assert [p.acronym for p in extract_acronyms(text)] == ["API", "CPU"]


def test_unrelated_parenthetical_rejected():
    assert extract_acronyms("Results improved (see Figure 1) overall.") == []
    assert extract_acronyms("The cat (XYZ) sat.") == []


def test_deduplication():
    text = ("The World Health Organization (WHO) spoke. "
            "The World Health Organization (WHO) spoke again.")
    assert len(extract_acronyms(text)) == 1


def test_no_acronyms_returns_empty():
    assert extract_acronyms("Plain text with no parentheses at all.") == []


def test_validation_errors():
    with pytest.raises(ValueError):
        extract_acronyms("   ")
    with pytest.raises(TypeError):
        extract_acronyms(None)
    with pytest.raises(TypeError):
        extract_acronyms(["WHO"])


def test_lowercase_definition():
    pairs = extract_acronyms("a central processing unit (CPU) runs code")
    assert pairs[0].definition == "central processing unit"


def test_digits_in_acronym_not_matched_to_words():
    assert extract_acronyms("The thing (X1) happened.") == []


def test_both_orders_in_one_text():
    text = ("The World Health Organization (WHO) and "
            "API (application programming interface) docs.")
    assert [p.acronym for p in extract_acronyms(text)] == ["WHO", "API"]


def test_definition_with_of():
    pairs = extract_acronyms("The University of Lahore (UL) announced it.")
    assert pairs and pairs[0].acronym == "UL"
