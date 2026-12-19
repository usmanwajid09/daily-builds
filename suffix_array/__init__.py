"""Suffix array construction, pattern search, and LCP array."""

from .suffix_array import (
    build_suffix_array,
    count_occurrences,
    lcp_array,
    longest_repeated_substring,
    search,
    suffixes,
)

__all__ = ["build_suffix_array", "count_occurrences", "lcp_array",
           "longest_repeated_substring", "search", "suffixes"]
