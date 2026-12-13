"""NIST score (Doddington, 2002)."""

from nist_score.nist_score import brevity_penalty, corpus_nist, sentence_nist, tokenize

__all__ = ["sentence_nist", "corpus_nist", "brevity_penalty", "tokenize"]
