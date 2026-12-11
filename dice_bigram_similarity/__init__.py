"""Dice coefficient over character bigrams."""
from .dice_bigram_similarity import (
    bigrams, dice_distance, dice_similarity, most_similar,
)

__all__ = ["bigrams", "dice_distance", "dice_similarity", "most_similar"]
