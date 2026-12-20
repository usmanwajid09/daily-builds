"""LZ78 dictionary compression."""

from .lz78_compressor import (compress, compression_stats, decode_tokens,
                              decompress, encode_tokens)

__all__ = ["compress", "compression_stats", "decode_tokens", "decompress",
           "encode_tokens"]
