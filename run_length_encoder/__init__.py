"""Run-length encoding for strings and bytes."""

from .run_length_encoder import (
    analyze,
    decode,
    decode_from_bytes,
    encode,
    encode_to_bytes,
)

__all__ = ["analyze", "decode", "decode_from_bytes", "encode",
           "encode_to_bytes"]
