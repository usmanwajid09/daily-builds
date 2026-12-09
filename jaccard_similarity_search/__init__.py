"""Jaccard similarity search over documents."""
from .jaccard_search import CORPUS, JaccardIndex, jaccard, shingles, tokenize

__all__ = ["CORPUS", "JaccardIndex", "jaccard", "shingles", "tokenize"]
