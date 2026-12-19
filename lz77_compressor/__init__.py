"""LZ77 dictionary compression with exact round-trip."""

from .lz77_compressor import (
    analyze,
    compress,
    compress_text,
    decompress,
    decompress_text,
)

__all__ = ["analyze", "compress", "compress_text", "decompress",
           "decompress_text"]
