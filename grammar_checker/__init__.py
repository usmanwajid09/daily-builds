"""Rule-based grammar checker: double words, agreement, articles, punctuation."""
from .checker import check_text, count_issues

__all__ = ["check_text", "count_issues"]
