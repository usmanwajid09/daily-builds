"""Delta + zigzag + varint encoding for integer sequences."""

from .delta_encoder import (
    analyze,
    decode_sequence,
    delta_decode,
    delta_encode,
    encode_sequence,
    varint_decode,
    varint_encode,
    zigzag_decode,
    zigzag_encode,
)

__all__ = ["analyze", "decode_sequence", "delta_decode", "delta_encode",
           "encode_sequence", "varint_decode", "varint_encode",
           "zigzag_decode", "zigzag_encode"]
