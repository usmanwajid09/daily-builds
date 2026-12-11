"""Simplified Word Mover's Distance with an exact min-cost-flow solver."""
from .word_movers_distance import (
    nearest_document, wmd_matrix, word_movers_distance,
)

__all__ = ["nearest_document", "wmd_matrix", "word_movers_distance"]
