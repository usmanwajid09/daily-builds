"""Simplified SPICE caption metric (semantic tuple F1)."""
from .spice_score import (
    corpus_spice,
    parse_tuples,
    spice_breakdown,
    spice_score,
    tokenize,
)

__all__ = [
    "corpus_spice",
    "parse_tuples",
    "spice_breakdown",
    "spice_score",
    "tokenize",
]
