"""Rule-based English prefix/root/suffix segmentation."""

from .morpheme_segmenter import (
    PREFIXES,
    SUFFIXES,
    analyze_word,
    morpheme_stats,
    segment_text,
    segment_word,
)

__all__ = [
    "PREFIXES",
    "SUFFIXES",
    "analyze_word",
    "morpheme_stats",
    "segment_text",
    "segment_word",
]
