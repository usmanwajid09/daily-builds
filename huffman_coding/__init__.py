"""Huffman coding from scratch: optimal prefix-free codes, compression stats."""
from .huffman import (
    HuffmanNode,
    average_code_length,
    build_codes,
    build_frequency_table,
    build_tree,
    compress,
    compression_ratio,
    decode,
    encode,
    entropy,
)

__all__ = [
    "HuffmanNode",
    "average_code_length",
    "build_codes",
    "build_frequency_table",
    "build_tree",
    "compress",
    "compression_ratio",
    "decode",
    "encode",
    "entropy",
]
