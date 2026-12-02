"""Toxicity classifier: lexicon + Naive Bayes (toxic / non-toxic)."""
from .model import ToxicityClassifier, tokenize, LEXICON, DEFAULT_TRAIN_DATA

__all__ = ["ToxicityClassifier", "tokenize", "LEXICON", "DEFAULT_TRAIN_DATA"]
