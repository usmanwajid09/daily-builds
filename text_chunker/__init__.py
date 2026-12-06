"""Noun-phrase chunker over POS-tagged text."""

from text_chunker.text_chunker import (
    Chunk,
    TextChunker,
    chunk,
    chunk_text,
    parse_tagged_text,
    simple_tag,
)

__all__ = ["Chunk", "TextChunker", "chunk", "chunk_text", "parse_tagged_text", "simple_tag"]
