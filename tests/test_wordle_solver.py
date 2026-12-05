"""Tests for the wordle_solver package."""

import pytest

from wordle_solver.solver import (
    WORD_LIST,
    compute_feedback,
    filter_candidates,
    suggest_next,
    solve,
    validate_word,
    validate_feedback,
)


# --- word list -------------------------------------------------------------

def test_word_list_has_at_least_150_five_letter_words():
    assert len(WORD_LIST) >= 150
    assert len(set(WORD_LIST)) == len(WORD_LIST)
    assert all(len(w) == 5 and w.islower() and w.isalpha() for w in WORD_LIST)
    for required in ("crane", "arise", "slate", "table", "house", "light", "world"):
        assert required in WORD_LIST


# --- feedback computation --------------------------------------------------

def test_feedback_all_green():
    assert compute_feedback("house", "house") == "ggggg"


def test_feedback_all_grey():
    assert compute_feedback("crane", "light") == "xxxxx"


def test_feedback_mixed_green_yellow_grey():
    # crane vs arise: c grey, r green, a yellow, n grey, e green
    assert compute_feedback("crane", "arise") == "xgyxg"


def test_feedback_duplicate_letters_in_guess():
    # "eerie" vs "house": only one 'e' in target, in position 4,
    # so the first two 'e's are grey and the last is green; 'r' and 'i' grey.
    assert compute_feedback("eerie", "house") == "xxxxg"
    # "eerie" vs "arise": target has one 'e' (last, green) and one 'r'.
    # Greens first: only pos 4 'e'. Remaining target letters: a, r, i, s.
    # pos 0 'e' and pos 1 'e': no 'e' left -> grey. pos 2 'r' -> yellow,
    # pos 3 'i' -> yellow.
    assert compute_feedback("eerie", "arise") == "xxyyg"


def test_feedback_duplicate_letters_in_target():
    # "hello" vs "hilly": h, l, l green; 'e' and 'o' grey.
    assert compute_feedback("hello", "hilly") == "gxggx"
    # "level" vs "lever": l,e,v,e green; last l grey.
    assert compute_feedback("level", "lever") == "ggggx"


# --- candidate filtering ---------------------------------------------------

def test_filter_candidates_keeps_only_matching_words():
    candidates = ["crane", "arise", "slate", "table", "house"]
    # "crane" vs "arise" gives xgyxg; only "arise" matches that pattern.
    assert filter_candidates(candidates, "crane", "xgyxg") == ["arise"]


def test_filter_candidates_with_yellow_constraint():
    candidates = ["crane", "arise", "slate", "table"]
    # "slate" vs "table": s grey, l/a/t yellow, e green -> "xyyyg".
    result = filter_candidates(candidates, "slate", "xyyyg")
    assert result == ["table"]


def test_filter_candidates_no_match_returns_empty():
    assert filter_candidates(["house", "light"], "crane", "ggggg") == []


# --- suggestion ------------------------------------------------------------

def test_suggest_next_returns_a_word_in_the_list():
    candidates = ["house", "light", "world"]
    guess = suggest_next(candidates)
    assert guess in WORD_LIST


def test_suggest_next_with_single_candidate_returns_it():
    assert suggest_next(["house"]) == "house"


def test_suggest_next_raises_on_empty_candidates():
    with pytest.raises(ValueError, match="no candidates"):
        suggest_next([])


def test_suggest_next_is_informative_not_random():
    # After "crane" -> all grey, the suggestion must share no letters
    # with "crane" (any word sharing a letter would be a wasted guess).
    remaining = filter_candidates(WORD_LIST, "crane", "xxxxx")
    guess = suggest_next(remaining)
    assert not set(guess) & set("crane")
    assert guess in WORD_LIST


# --- full solve ------------------------------------------------------------

def test_solve_house_within_six_guesses():
    history = solve("house")
    assert history[-1] == "house"
    assert len(history) <= 6
    assert history[0] == "crane"


def test_solve_light_and_world_within_six_guesses():
    for target in ("light", "world"):
        history = solve(target)
        assert history[-1] == target
        assert len(history) <= 6


def test_solve_every_word_in_list_within_six_guesses():
    # Exhaustive check over the whole built-in list (fast: ~200 words).
    worst = 0
    for target in WORD_LIST:
        history = solve(target)
        assert history[-1] == target
        worst = max(worst, len(history))
    assert worst <= 6


# --- validation / edge cases -----------------------------------------------

def test_validate_word_rejects_bad_words():
    for bad in ("toolong", "shrt", "UPPER", "w0rd5", "", "ab cd", 123, None):
        with pytest.raises(ValueError):
            validate_word(bad)


def test_validate_feedback_rejects_bad_feedback():
    for bad in ("gggg", "gggggg", "gzxxx", "g y x", "12345", 42, None):
        with pytest.raises(ValueError):
            validate_feedback(bad)


def test_validate_feedback_accepts_b_as_grey_alias():
    assert validate_feedback("gbxxx") == "gxxxx"


def test_compute_feedback_rejects_invalid_words():
    with pytest.raises(ValueError):
        compute_feedback("toolong", "house")
    with pytest.raises(ValueError):
        compute_feedback("house", "UPPER")


def test_filter_candidates_rejects_invalid_feedback():
    with pytest.raises(ValueError):
        filter_candidates(WORD_LIST, "crane", "zzzzz")


def test_solve_rejects_target_not_in_word_list():
    with pytest.raises(ValueError, match="not in the word list"):
        solve("zebra")


def test_solve_rejects_invalid_target():
    with pytest.raises(ValueError):
        solve("toolong")
