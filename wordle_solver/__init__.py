"""Wordle constraint solver — feedback, filtering, and best-next-guess."""

from .solver import (
    WORD_LIST,
    FIRST_GUESS,
    MAX_GUESSES,
    compute_feedback,
    filter_candidates,
    suggest_next,
    solve,
    validate_word,
    validate_feedback,
)

__all__ = [
    "WORD_LIST",
    "FIRST_GUESS",
    "MAX_GUESSES",
    "compute_feedback",
    "filter_candidates",
    "suggest_next",
    "solve",
    "validate_word",
    "validate_feedback",
]
