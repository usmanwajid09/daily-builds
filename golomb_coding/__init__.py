"""Golomb and Rice coding for non-negative integers."""

from .golomb_coding import (
    decode,
    decode_bytes,
    decode_rice,
    encode,
    encode_rice,
    encode_to_bytes,
    encode_value,
    suggest_m,
)

__all__ = [
    "encode_value",
    "encode",
    "decode",
    "encode_to_bytes",
    "decode_bytes",
    "encode_rice",
    "decode_rice",
    "suggest_m",
]
