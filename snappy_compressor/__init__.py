"""Snappy-style block compression for bytes."""

from .snappy_compressor import (
    compression_ratio,
    compress,
    decode_varint,
    decompress,
    encode_varint,
)

__all__ = [
    "compression_ratio", "compress", "decode_varint", "decompress",
    "encode_varint",
]
