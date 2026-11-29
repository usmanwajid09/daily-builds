"""Edit-distance utilities: Levenshtein, Damerau-Levenshtein,
normalized similarity, fuzzy best-match search."""

from edit_distance.edit_distance import (
    levenshtein,
    damerau_levenshtein,
    normalized_similarity,
    best_match,
    distance_matrix,
)

__all__ = [
    "levenshtein",
    "damerau_levenshtein",
    "normalized_similarity",
    "best_match",
    "distance_matrix",
]
