"""TER - Translation Edit Rate."""

from ter_score.ter_score import corpus_ter, edit_distance, sentence_ter, tokenize

__all__ = ["sentence_ter", "corpus_ter", "edit_distance", "tokenize"]
