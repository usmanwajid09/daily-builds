"""Tests for Lesk word-sense disambiguation (lesk_wsd)."""

import pytest

from lesk_wsd.lesk import (
    SENSES,
    disambiguate,
    extended_lesk,
    rank_senses,
    simplified_lesk,
    tokenize,
)


# --- core behaviour: simplified Lesk picks the right sense ---


def test_bank_financial_context():
    result = disambiguate(
        "bank", "She deposited her savings and applied for a loan at the bank."
    )
    assert result["sense_id"] == "bank#1"
    assert result["score"] == 1
    assert result["overlap_words"] == ["savings"]
    assert "financial institution" in result["gloss"]


def test_bank_river_context():
    result = disambiguate(
        "bank", "We sat on the muddy river bank and watched the boats pass."
    )
    assert result["sense_id"] == "bank#2"
    assert result["score"] >= 3


def test_bat_animal_context():
    result = disambiguate(
        "bat", "A bat flew out of the dark cave at night hunting insects."
    )
    assert result["sense_id"] == "bat#2"
    assert result["score"] == 6


def test_bat_sport_context():
    result = disambiguate(
        "bat", "The batsman swung his bat and hit the ball for a six."
    )
    assert result["sense_id"] == "bat#1"


def test_light_weight_context():
    result = disambiguate(
        "light", "The suitcase was light enough to carry with one hand."
    )
    assert result["sense_id"] == "light#3"


def test_plant_factory_context():
    result = disambiguate(
        "plant", "The car plant employs thousands of workers in the city."
    )
    assert result["sense_id"] == "plant#2"


def test_crane_machine_context():
    result = disambiguate(
        "crane", "The crane lifted the steel beam onto the roof."
    )
    assert result["sense_id"] == "crane#1"


def test_crane_bird_context():
    result = disambiguate(
        "crane", "A crane waded through the shallow marsh looking for fish."
    )
    assert result["sense_id"] == "crane#2"


# --- ranking API ---


def test_rank_senses_returns_all_senses_sorted():
    ranked = rank_senses(
        "bank", "She deposited her savings at the bank.", method="simplified"
    )
    assert [r["sense_id"] for r in ranked] == ["bank#1", "bank#2", "bank#3"]
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    assert all(set(r) >= {"sense_id", "gloss", "score"} for r in ranked)


def test_simplified_and_extended_agree_on_clear_cases():
    context = "A bat flew out of the dark cave at night hunting insects."
    assert simplified_lesk("bat", context)[0]["sense_id"] == "bat#2"
    assert extended_lesk("bat", context)[0]["sense_id"] == "bat#2"


def test_extended_scores_never_below_simplified():
    for word in SENSES:
        context = f"The {word} was near the river and the money."
        simp = {r["sense_id"]: r["score"] for r in simplified_lesk(word, context)}
        ext = {r["sense_id"]: r["score"] for r in extended_lesk(word, context)}
        for sense_id, score in simp.items():
            assert ext[sense_id] >= score


def test_extended_breaks_simplified_tie():
    context = "The bank keeps a record of every approved deposit."
    simp = simplified_lesk("bank", context)
    assert simp[0]["score"] == simp[1]["score"] == 1  # tied
    best = disambiguate("bank", context, method="extended")
    assert best["sense_id"] == "bank#1"
    assert best["score"] == 2


def test_target_word_itself_does_not_inflate_score():
    ranked = simplified_lesk("bank", "bank bank bank")
    assert all(r["score"] == 0 for r in ranked)


def test_word_lookup_is_case_insensitive():
    assert disambiguate("BANK", "She deposited her savings.")["sense_id"] == "bank#1"


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Bank And A River") == {"bank", "river"}


# --- validation errors ---


def test_empty_word_raises():
    with pytest.raises(ValueError, match="word must not be empty"):
        disambiguate("", "some context")


def test_whitespace_context_raises():
    with pytest.raises(ValueError, match="context must not be empty"):
        disambiguate("bank", "   ")


def test_unknown_word_raises():
    with pytest.raises(ValueError, match="unknown word"):
        disambiguate("quux", "some context here")


def test_non_string_word_raises():
    with pytest.raises(TypeError, match="word must be a string"):
        disambiguate(42, "some context")


def test_non_string_context_raises():
    with pytest.raises(TypeError, match="context must be a string"):
        disambiguate("bank", None)


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="unknown method"):
        rank_senses("bank", "some context", method="bogus")
