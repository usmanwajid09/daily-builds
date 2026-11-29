"""Sentence segmentation with abbreviation, decimal, ellipsis and
quote handling."""

from sentence_tokenizer.sentence_tokenizer import (
    SentenceTokenizer,
    tokenize,
    tokenize_with_spans,
)

__all__ = ["SentenceTokenizer", "tokenize", "tokenize_with_spans"]
