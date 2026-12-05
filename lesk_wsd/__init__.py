"""Lesk word-sense disambiguation from scratch (stdlib only)."""

from .lesk import (
    SENSES,
    STOPWORDS,
    disambiguate,
    extended_lesk,
    rank_senses,
    simplified_lesk,
    tokenize,
)

__all__ = [
    "SENSES",
    "STOPWORDS",
    "disambiguate",
    "extended_lesk",
    "rank_senses",
    "simplified_lesk",
    "tokenize",
]
