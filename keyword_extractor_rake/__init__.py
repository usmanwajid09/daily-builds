"""RAKE keyword extraction."""
from .rake import DEFAULT_STOPWORDS, RakeKeywordExtractor, candidate_phrases, extract_keywords, word_scores

__all__ = ["DEFAULT_STOPWORDS", "RakeKeywordExtractor", "candidate_phrases", "extract_keywords", "word_scores"]
