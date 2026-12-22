"""Punycode codec (RFC 3492) for a single DNS label."""

from .punycode_codec import (
    decode,
    decode_label,
    decode_raw,
    encode,
    encode_label,
    encode_raw,
)

__all__ = ["encode", "decode", "encode_raw", "decode_raw",
           "encode_label", "decode_label"]
