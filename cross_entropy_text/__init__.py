"""Cross-entropy and perplexity under a bigram model."""
from .cross_entropy_text import BigramModel, compare_corpora, tokenize

__all__ = ["BigramModel", "compare_corpora", "tokenize"]
