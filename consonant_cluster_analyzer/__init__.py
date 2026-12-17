"""Consonant cluster (onset/coda) analysis and pronounceability."""

from .consonant_cluster_analyzer import (
    CONSONANTS,
    VOWELS,
    analyze_text,
    analyze_word,
    cluster_frequency,
    find_clusters,
    max_cluster_length,
    pronounceability_score,
)

__all__ = [
    "CONSONANTS",
    "VOWELS",
    "analyze_text",
    "analyze_word",
    "cluster_frequency",
    "find_clusters",
    "max_cluster_length",
    "pronounceability_score",
]
