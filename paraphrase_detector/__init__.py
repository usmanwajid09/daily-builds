"""Paraphrase detector: TF-IDF + token overlap + word-order features."""
from .model import ParaphraseDetector, tokenize

__all__ = ["ParaphraseDetector", "tokenize"]
